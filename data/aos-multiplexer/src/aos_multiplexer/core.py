import logging
import random

from .config import MultiplexerConfig, AzureDeploymentConfig, MsalDeploymentConfig
from .exception import ConfigurationError, ModelGroupNotFoundError

logger = logging.getLogger("aos_multiplexer")


class AosMultiplexer:
    """
    Holds MultiplexerConfig and provides random deployment selection
    for Azure (api-key) groups. MSAL groups are dispatched directly
    by LangChainClientFactory via MsalChatLLM.
    """

    def __init__(self, config: MultiplexerConfig):
        self.config = config
        logger.info(
            "Initialized AosMultiplexer with groups: %s",
            [g.group_name for g in config.groups],
        )

    def get_deployment(self, group_name: str) -> AzureDeploymentConfig:
        """
        Return a random Azure deployment from the named group.

        Raises:
            ModelGroupNotFoundError: If the group doesn't exist.
            ConfigurationError: If the group contains no Azure deployments.
        """
        group_map = {g.group_name: g for g in self.config.groups}
        if group_name not in group_map:
            raise ModelGroupNotFoundError(
                f"Group '{group_name}' not found. "
                f"Available groups: {set(group_map.keys())}"
            )

        group = group_map[group_name]
        azure_deployments = [
            d for d in group.deployments if isinstance(d, AzureDeploymentConfig)
        ]
        if not azure_deployments:
            raise ConfigurationError(
                f"Group '{group_name}' has no Azure deployments."
            )
        return random.choice(azure_deployments)


# Pre-rename class name. Kept so `from kivor_multiplexer.core import
# KivorMultiplexer` still resolves - the shim package aliases the MODULE, which
# is not enough for a from-import of the class. Same object, not a subclass.
KivorMultiplexer = AosMultiplexer
