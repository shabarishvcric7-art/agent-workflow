from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings

from .config import AzureDeploymentConfig, MsalDeploymentConfig
from .core import AosMultiplexer
from .exception import ModelGroupNotFoundError
from .msal_provider import MsalChatLLM, MsalEmbeddings


class LangChainClientFactory:
    """
    Factory that returns a LangChain-compatible model for the requested group.

    - 'chat' groups      → AzureChatOpenAI
    - 'embedding' groups → AzureOpenAIEmbeddings
    - 'msal_chat' groups → MsalChatLLM (direct HTTP with Bearer token)
    """

    def __init__(self, multiplexer: AosMultiplexer):
        self.multiplexer = multiplexer

    def get_client(self, group_name: str, **kwargs):
        """
        Return the appropriate LangChain client for *group_name*.

        Args:
            group_name: Logical group name matching model_type in llm_configs
                        (e.g. 'chat', 'embedding', 'msal_chat').
            **kwargs: Optional overrides forwarded to the client constructor
                      (e.g. temperature, max_tokens).

        Raises:
            ModelGroupNotFoundError: If group_name is not in the config.
        """
        group_map = {g.group_name: g for g in self.multiplexer.config.groups}
        if group_name not in group_map:
            raise ModelGroupNotFoundError(
                f"Group '{group_name}' not found. "
                f"Available groups: {set(group_map.keys())}"
            )

        group = group_map[group_name]
        first = group.deployments[0]

        if isinstance(first, MsalDeploymentConfig):
            if group_name == "embedding":
                return MsalEmbeddings(
                    api_base=first.api_base,
                    deployment_name=first.deployment_name,
                    api_version=first.api_version,
                    api_key_raw=first.api_key,
                )
            return MsalChatLLM(
                api_base=first.api_base,
                deployment_name=first.deployment_name,
                api_version=first.api_version,
                api_key_raw=first.api_key,
                temperature=kwargs.get("temperature", 0.7),
                max_tokens=kwargs.get("max_tokens"),  # None = the model's own maximum
            )

        # Azure API-key path — pick a random deployment for simple load balancing
        deployment = self.multiplexer.get_deployment(group_name)
        api_key = deployment.api_key.get_secret_value()

        if group_name == "embedding":
            return AzureOpenAIEmbeddings(
                azure_deployment=deployment.deployment_name,
                azure_endpoint=deployment.api_base,
                api_key=api_key,
                openai_api_version=deployment.api_version,
            )

        return AzureChatOpenAI(
            azure_deployment=deployment.deployment_name,
            azure_endpoint=deployment.api_base,
            api_key=api_key,
            openai_api_version=deployment.api_version,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens"),  # None = the model's own maximum
        )
