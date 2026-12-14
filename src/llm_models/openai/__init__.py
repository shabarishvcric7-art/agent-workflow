import os

from aos_multiplexer import (
    AosMultiplexer,
    LangChainClientFactory,
    ModelGroupConfig,
    MsalDeploymentConfig,
    MsalEmbeddings,
    MultiplexerConfig,
)


_EMBED_NOT_CONFIGURED = (
    "ROKGPT_EMBED_DEPLOYMENT_NAME is not set. Embeddings require a dedicated "
    "embedding deployment (e.g. text-embedding-ada-002) — the chat deployment "
    "returns HTTP 400 on /embeddings, so there is no safe fallback. Set the "
    "variable on this app's backend env and restart."
)


class _UnconfiguredEmbeddings:
    """Stand-in used when no embedding deployment is configured.

    Raises on use rather than at construction so the app still starts; callers
    (agent memory, prompt search) already catch and log per-call failures.
    """

    def _fail(self, *_args, **_kwargs):
        raise RuntimeError(_EMBED_NOT_CONFIGURED)

    embed_documents = _fail
    embed_query = _fail
    aembed_documents = _fail
    aembed_query = _fail


class ModelUtils:
    def __init__(
        self, model_name="gpt-4o-mini", temperature=0.7, embed_model_name=None
    ):
        """
        Initialize ModelUtils. LLM credentials are read from environment variables at runtime.

        Args:
            model_name: Unused, kept for backward compatibility
            temperature: Temperature for LLM responses
            embed_model_name: Unused, kept for backward compatibility
        """
        llm_configs = self._load_llm_configs()

        if not llm_configs:
            raise ValueError("No LLM configurations found in local file or environment")

        # All LLM calls go through the ROKGPT gateway via MSAL Bearer token.
        deployments = [
            MsalDeploymentConfig(
                deployment_name=config["deployment_name"],
                api_base=config["api_base"],
                api_key=config["api_key"],
                api_version=config.get("api_version", "2024-10-21"),
                base_model=config.get("base_model"),
            )
            for config in llm_configs
        ]

        multiplexer_config = MultiplexerConfig(
            groups=[
                ModelGroupConfig(
                    group_name="msal_chat",
                    deployments=deployments,
                )
            ],
        )

        self.multiplexer = AosMultiplexer(multiplexer_config)
        self.client_factory = LangChainClientFactory(self.multiplexer)
        self.llm = self.client_factory.get_client("msal_chat", temperature=temperature)
        self.embedding = self._build_embedding()

    def _build_embedding(self):
        """Build embedding model — uses MSAL gateway via ROKGPT_* env vars.

        The embedding deployment is NOT interchangeable with the chat one: the
        gateway 400s when a chat deployment is called on /embeddings. Falling
        back to ROKGPT_DEPLOYMENT_NAME therefore turns a missing-config error
        into a runtime failure far from its cause, so require the real value.
        """
        api_key = os.environ.get("ROKGPT_API_KEY", "")
        api_base = os.environ.get("ROKGPT_API_BASE", "")
        deployment = os.environ.get("ROKGPT_EMBED_DEPLOYMENT_NAME", "")
        api_version = os.environ.get("ROKGPT_API_VERSION", "2024-10-21")
        if api_base and not deployment:
            # Deliberately NOT raising here: this runs at app import, and a hard
            # failure would crash-loop every app deployed before the env var
            # existed. _UnconfiguredEmbeddings defers the error to the first
            # actual call, where the memory store logs it with full context.
            return _UnconfiguredEmbeddings()
        if api_base and deployment:
            return MsalEmbeddings(
                api_base=api_base,
                deployment_name=deployment,
                api_version=api_version,
                api_key_raw=api_key,
            )
        # Fallback: direct AzureOpenAIEmbeddings for local dev
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            azure_deployment=os.environ.get(
                "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002"
            ),
            api_version=os.environ.get(
                "AZURE_OPENAI_API_VERSION", "2024-02-15-preview"
            ),
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
        )

    def _load_llm_configs(self):
        """Load ROKGPT credentials from environment variables."""
        return self._rokgpt_from_env()

    def _rokgpt_from_env(self):
        """Build ROKGPT MSAL config from environment variables. All vars are required."""
        required = {
            "ROKGPT_API_KEY": os.environ.get("ROKGPT_API_KEY"),
            "ROKGPT_API_BASE": os.environ.get("ROKGPT_API_BASE"),
            "ROKGPT_DEPLOYMENT_NAME": os.environ.get("ROKGPT_DEPLOYMENT_NAME"),
            "ROKGPT_API_VERSION": os.environ.get("ROKGPT_API_VERSION"),
        }
        missing = [k for k, v in required.items() if not v]
        if missing:
            raise ValueError(f"Missing required env vars: {', '.join(missing)}")
        return [
            {
                "model_type": "msal_chat",
                "deployment_name": required["ROKGPT_DEPLOYMENT_NAME"],
                "api_base": required["ROKGPT_API_BASE"],
                "api_key": required["ROKGPT_API_KEY"],
                "api_version": required["ROKGPT_API_VERSION"],
                "base_model": os.environ.get("BASE_MODEL"),
            }
        ]

    async def chat_(self, user_input, system_instruction=None):
        """
        Async chat method using Aos Multiplexer.

        Args:
            user_input: User's message
            system_instruction: Optional system instruction

        Returns:
            LLM response content
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = []
        if system_instruction:
            messages.append(SystemMessage(content=system_instruction))
        messages.append(HumanMessage(content=user_input))

        response = await self.llm.ainvoke(messages)
        return response.content

    def chat_sync(self, user_input, system_instruction=None):
        """
        Synchronous chat method using Aos Multiplexer.

        Args:
            user_input: User's message
            system_instruction: Optional system instruction

        Returns:
            LLM response content
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = []
        if system_instruction:
            messages.append(SystemMessage(content=system_instruction))
        messages.append(HumanMessage(content=user_input))

        response = self.llm.invoke(messages)
        return response.content

    def code_chat(self, user_input, system_instruction=None):
        """
        Synchronous code chat (backward compatibility).

        Args:
            user_input: User's message
            system_instruction: Optional system instruction

        Returns:
            LLM response content
        """
        return self.chat_sync(user_input, system_instruction)
