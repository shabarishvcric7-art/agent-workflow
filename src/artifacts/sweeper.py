"""Daily retention sweep (plan "Retention" 3).

Postgres is the authority on expiry; the ADLS lifecycle rule is the backstop
that frees storage. Each run:

1. deletes expired versions (row + blob, if the lifecycle rule has not yet);
2. for expired artifacts: deletes their state and interactions, deletes any
   remaining version blobs, and flags the row ``is_deleted``;
3. hard-deletes artifact rows 30 days after they expired (the window keeps
   "this artifact expired" answerable as 410 instead of 404 for a while).

One replica per day: a Redis ``SET NX EX`` lock keyed on the date, the same
pattern as the product-events backup. Fail-open everywhere.
"""

import asyncio
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

from src.artifacts.models import (
    Artifact,
    ArtifactInteraction,
    ArtifactState,
    ArtifactVersion,
)

logger = logging.getLogger("aos.artifacts")

HARD_DELETE_AFTER = timedelta(days=30)
_LOCK_KEY = "aos:artifacts:sweep:{day}"
_LOCK_TTL_SECONDS = 20 * 60 * 60
_BATCH = 500


def sweep(session_factory: Callable, store, now: datetime | None = None) -> dict[str, int]:
    """One retention pass. Returns counts; never raises for a single bad blob."""
    current = now or datetime.now(timezone.utc)
    counts = {"versions": 0, "artifacts_expired": 0, "artifacts_purged": 0, "blobs": 0, "blob_errors": 0}

    def _drop_blob(path: str) -> None:
        if store is None or not path:
            return
        try:
            store.delete(path)
            counts["blobs"] += 1
        except Exception:
            counts["blob_errors"] += 1
            logger.warning("Artifact sweep: blob delete failed for %s", path, exc_info=True)

    session = session_factory()
    try:
        # 1. expired versions (also the old versions of live artifacts)
        while True:
            versions = (
                session.query(ArtifactVersion)
                .filter(ArtifactVersion.expires_at <= current)
                .limit(_BATCH)
                .all()
            )
            if not versions:
                break
            for version in versions:
                _drop_blob(version.blob_path)
                session.delete(version)
                counts["versions"] += 1
            session.commit()

        # 2. expired artifacts: state, interactions, flag
        while True:
            rows = (
                session.query(Artifact)
                .filter(Artifact.expires_at <= current, Artifact.is_deleted.is_(False))
                .limit(_BATCH)
                .all()
            )
            if not rows:
                break
            ids = [r.id for r in rows]
            for version in session.query(ArtifactVersion).filter(ArtifactVersion.artifact_id.in_(ids)):
                _drop_blob(version.blob_path)
                session.delete(version)
                counts["versions"] += 1
            session.query(ArtifactState).filter(ArtifactState.artifact_id.in_(ids)).delete(
                synchronize_session=False
            )
            session.query(ArtifactInteraction).filter(
                ArtifactInteraction.artifact_id.in_(ids)
            ).delete(synchronize_session=False)
            for row in rows:
                row.is_deleted = True
                counts["artifacts_expired"] += 1
            session.commit()

        # 3. hard delete 30 days after expiry (and soft-deleted rows as well)
        cutoff = current - HARD_DELETE_AFTER
        while True:
            ids = [
                aid
                for (aid,) in session.query(Artifact.id)
                .filter(Artifact.expires_at <= cutoff)
                .limit(_BATCH)
                .all()
            ]
            if not ids:
                break
            for version in session.query(ArtifactVersion).filter(ArtifactVersion.artifact_id.in_(ids)):
                _drop_blob(version.blob_path)
                session.delete(version)
            session.query(ArtifactState).filter(ArtifactState.artifact_id.in_(ids)).delete(
                synchronize_session=False
            )
            session.query(ArtifactInteraction).filter(
                ArtifactInteraction.artifact_id.in_(ids)
            ).delete(synchronize_session=False)
            counts["artifacts_purged"] += (
                session.query(Artifact).filter(Artifact.id.in_(ids)).delete(synchronize_session=False)
            )
            session.commit()
    except Exception:
        session.rollback()
        logger.exception("Artifact sweep failed")
    finally:
        session.close()
    return counts


def acquire_day_lock(redis_client: Any, day: date) -> bool:
    try:
        return bool(
            redis_client.set(
                _LOCK_KEY.format(day=day.isoformat()),
                datetime.now(timezone.utc).isoformat(),
                nx=True,
                ex=_LOCK_TTL_SECONDS,
            )
        )
    except Exception:
        logger.exception("Artifact sweep: lock acquisition failed")
        return False


def seconds_until(now: datetime, hour_utc: int = 3) -> float:
    candidate = now.replace(hour=hour_utc, minute=17, second=0, microsecond=0)
    if candidate <= now:
        candidate += timedelta(days=1)
    return max(0.0, (candidate - now).total_seconds())


async def daily_sweep_runner(
    session_factory: Callable,
    store_factory: Callable,
    redis_client: Any,
    *,
    hour_utc: int = 3,
    clock: Callable[[], datetime] | None = None,
    sleep=asyncio.sleep,
) -> None:
    """Sleep to the daily slot, take the day's lock, sweep; repeat forever."""
    now_fn = clock or (lambda: datetime.now(timezone.utc))
    while True:
        try:
            await sleep(seconds_until(now_fn(), hour_utc))
            day = now_fn().date()
            if not acquire_day_lock(redis_client, day):
                logger.info("Artifact sweep: another replica owns %s", day)
                continue
            counts = await asyncio.to_thread(sweep, session_factory, store_factory(), now_fn())
            logger.info("Artifact sweep complete: %s", counts)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Artifact sweep runner iteration failed")
            await sleep(60)
