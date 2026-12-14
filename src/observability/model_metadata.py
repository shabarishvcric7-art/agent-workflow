"""Model attribution for clients that do not expose LangSmith parameters."""

import logging

logger = logging.getLogger(__name__)


def tag_model_metadata(model):
    """Keep the original client; attach callback metadata only, never API args."""
    try:
        name = next(
            (
                value
                for key in ("deployment_name", "model_name", "model")
                if isinstance(value := getattr(model, key, None), str) and value.strip()
            ),
            None,
        )
        if name:
            metadata = dict(getattr(model, "metadata", None) or {})
            metadata.setdefault("ls_model_name", name)
            model.metadata = metadata
    except Exception:
        logger.debug("Could not attach model telemetry metadata")
    return model
