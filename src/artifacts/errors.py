"""Artifact errors, each carrying the HTTP status the API answers with."""


class ArtifactError(Exception):
    status_code = 400

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class ArtifactsDisabled(ArtifactError):
    status_code = 404

    def __init__(self, detail: str = "Artifacts are not enabled"):
        super().__init__(detail)


class ArtifactNotFound(ArtifactError):
    status_code = 404

    def __init__(self, detail: str = "Artifact not found"):
        super().__init__(detail)


class ArtifactExpired(ArtifactError):
    status_code = 410

    def __init__(self, detail: str = "This artifact expired"):
        super().__init__(detail)


class ArtifactTooLarge(ArtifactError):
    status_code = 413


class ArtifactLimitReached(ArtifactError):
    status_code = 429


class ArtifactInvalid(ArtifactError):
    status_code = 422


class ArtifactStorageUnavailable(ArtifactError):
    status_code = 503

    def __init__(self, detail: str = "Artifact storage is unavailable"):
        super().__init__(detail)


class ArtifactFormatInvalid(ArtifactInvalid):
    """The page breaks the AgentOS page format (src/artifacts/format.py).

    ``detail`` lists every rule broken and its fix; the tool hands it to the
    model, which corrects the page and calls again. ``content`` is the page as
    checked (normalised and auto-fixed), ``report`` the lint report and
    ``fixed`` what the auto-fix changed: the tool keeps them as a draft.
    """

    def __init__(self, detail: str, *, report=None, content: str | None = None, fixed=None):
        super().__init__(detail)
        self.report = report
        self.content = content
        self.fixed = list(fixed or [])
