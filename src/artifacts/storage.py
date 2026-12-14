"""Where artifact HTML lives: ADLS (``aos-artifacts`` container) or Postgres.

Every version is written ONCE under a path that is never reused, so the blob's
creation time is the retention clock the ADLS lifecycle rule acts on
(``aos-artifacts/{env}/{yyyy}/{mm}/{artifact_id}/v{n}.html``).

``ARTIFACTS_STORAGE``: ``adls`` | ``postgres`` | ``auto`` (ADLS when the ADLS
service principal is configured, else the ``artifact_blobs`` table). Building a
store never raises; a store that cannot be built is ``None`` and the feature
stays off for that process.
"""

import logging
from datetime import datetime, timezone
from functools import lru_cache
from typing import Callable, Protocol

logger = logging.getLogger("aos.artifacts")


class BlobStore(Protocol):
    kind: str

    def put(self, path: str, data: bytes) -> None: ...

    def get(self, path: str) -> bytes: ...

    def delete(self, path: str) -> None: ...


class BlobNotFound(Exception):
    """The blob is gone (deleted by the lifecycle rule or the sweeper)."""


def blob_path(env_prefix: str, artifact_id: str, version: int, when: datetime) -> str:
    """Path of one version, relative to the container."""
    return f"{env_prefix}/{when:%Y}/{when:%m}/{artifact_id}/v{int(version)}.html"


class PostgresBlobStore:
    """Fallback store: one ``artifact_blobs`` row per version (≤ 2 MB each)."""

    kind = "postgres"

    def __init__(self, session_factory: Callable):
        self._session_factory = session_factory

    def _run(self, fn):
        session = self._session_factory()
        try:
            result = fn(session)
            session.commit()
            return result
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def put(self, path: str, data: bytes) -> None:
        from src.artifacts.models import ArtifactBlob

        def _put(session):
            row = session.get(ArtifactBlob, path)
            if row is None:
                session.add(
                    ArtifactBlob(path=path, content=data, created_at=datetime.now(timezone.utc))
                )
            else:  # never expected: version paths are not reused
                row.content = data

        self._run(_put)

    def get(self, path: str) -> bytes:
        from src.artifacts.models import ArtifactBlob

        def _get(session):
            row = session.get(ArtifactBlob, path)
            if row is None:
                raise BlobNotFound(path)
            return bytes(row.content)

        return self._run(_get)

    def delete(self, path: str) -> None:
        from src.artifacts.models import ArtifactBlob

        self._run(
            lambda session: session.query(ArtifactBlob)
            .filter(ArtifactBlob.path == path)
            .delete(synchronize_session=False)
        )


@lru_cache(maxsize=4)
def _adls_service_client(account_url: str, tenant_id: str, client_id: str, client_secret: str):
    from azure.identity import ClientSecretCredential
    from azure.storage.filedatalake import DataLakeServiceClient

    credential = ClientSecretCredential(
        tenant_id=tenant_id, client_id=client_id, client_secret=client_secret
    )
    return DataLakeServiceClient(account_url=account_url, credential=credential)


class AdlsBlobStore:
    """ADLS Gen2 store, authenticated with the backend's ClientSecretCredential."""

    kind = "adls"

    def __init__(self, container: str, account_url: str, tenant_id: str, client_id: str, client_secret: str):
        self.container = container
        self._args = (account_url, tenant_id, client_id, client_secret)

    def _file(self, path: str):
        try:  # the platform's shared, cached client when available
            from src.utility.adls_util import get_service_client

            service = get_service_client(*self._args)
        except ImportError:
            service = _adls_service_client(*self._args)
        return service.get_file_system_client(file_system=self.container).get_file_client(path)

    def put(self, path: str, data: bytes) -> None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            self._upload(path, data)
        except ResourceNotFoundError as exc:
            if getattr(exc, "error_code", None) != "FilesystemNotFound":
                raise
            # First write on an account without the container: create it once,
            # so a new environment needs no manual storage step.
            self._create_container()
            self._upload(path, data)

    def _upload(self, path: str, data: bytes) -> None:
        from azure.core import MatchConditions
        from azure.storage.filedatalake import ContentSettings

        # A version is immutable. ``overwrite=False`` does not mean "create only":
        # the SDK then skips creating the file and appends to an existing one, so
        # every new path fails with PathNotFound. ``overwrite=True`` creates the
        # file, and ``IfMissing`` makes that create refuse a path that exists.
        self._file(path).upload_data(
            data=data,
            overwrite=True,
            match_condition=MatchConditions.IfMissing,
            content_settings=ContentSettings(content_type="text/html; charset=utf-8"),
        )

    def _create_container(self) -> None:
        from azure.core.exceptions import ResourceExistsError

        try:  # the platform's shared, cached client when available
            from src.utility.adls_util import get_service_client

            service = get_service_client(*self._args)
        except ImportError:
            service = _adls_service_client(*self._args)
        try:
            service.get_file_system_client(file_system=self.container).create_file_system()
            logger.info("Created ADLS container %s for artifacts", self.container)
        except ResourceExistsError:
            pass  # another pod created it first

    def get(self, path: str) -> bytes:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return self._file(path).download_file().readall()
        except ResourceNotFoundError as exc:
            raise BlobNotFound(path) from exc

    def delete(self, path: str) -> None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            self._file(path).delete_file()
        except ResourceNotFoundError:
            pass  # already removed by the lifecycle rule


def _adls_credentials() -> tuple[str, str, str, str] | None:
    try:
        from src.config import AzureADLS  # platform only

        values = (
            AzureADLS.adls_account_url,
            AzureADLS.adls_tenant_id,
            AzureADLS.adls_client_id,
            AzureADLS.adls_client_secret,
        )
    except Exception:
        import os

        values = (
            os.environ.get("ADLS_ACCOUNT_URL"),
            os.environ.get("ADLS_TENANT_ID"),
            os.environ.get("ADLS_CLIENT_ID"),
            os.environ.get("ADLS_CLIENT_SECRET"),
        )
    if all(v and str(v).strip() for v in values):
        return tuple(str(v).strip() for v in values)  # type: ignore[return-value]
    return None


def build_store(settings, session_factory: Callable | None) -> BlobStore | None:
    """The store ``settings.storage`` names, or ``None`` when it cannot be built."""
    mode = settings.storage
    try:
        if mode in ("adls", "auto"):
            creds = _adls_credentials()
            if creds is not None:
                return AdlsBlobStore(settings.container, *creds)
            if mode == "adls":
                logger.warning(
                    "ARTIFACTS_STORAGE=adls but the ADLS service principal is not "
                    "configured; artifacts are unavailable"
                )
                return None
        if session_factory is None:
            return None
        return PostgresBlobStore(session_factory)
    except Exception:
        logger.exception("Artifact storage could not be initialised")
        return None
