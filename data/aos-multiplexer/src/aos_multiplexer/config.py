from typing import Annotated, List, Literal, Optional, Union
from pydantic import BaseModel, Field, SecretStr


class AzureDeploymentConfig(BaseModel):
    """Configuration for a single Azure OpenAI deployment (API-key auth)."""

    model_type: Literal["chat", "embedding"] = Field(
        default="chat",
        description="Matches the model_type column in llm_configs: 'chat' or 'embedding'.",
    )
    deployment_name: str = Field(..., description="The Azure deployment name (e.g., 'gpt-4-instance-1')")
    api_base: str = Field(..., description="The full Azure Endpoint URL")
    api_key: SecretStr = Field(..., description="Azure API Key")
    api_version: str = Field(default="2023-05-15", description="Azure API Version")
    base_model: Optional[str] = Field(
        None,
        description="The underlying OpenAI model name (e.g. 'gpt-4') used for cost/token tracking.",
    )


class MsalDeploymentConfig(BaseModel):
    """
    Configuration for a deployment authenticated via MSAL client-credential flow.

    The raw api_key column value must contain XML-delimited credentials:
        <client_id>VALUE</client_id>
        <client_secret>VALUE</client_secret>
        <tenant_id>VALUE</tenant_id>
        <subscription_key>VALUE</subscription_key>   # optional

    model_type must be 'msal_chat' in the llm_configs table.
    """

    model_type: Literal["msal_chat"] = "msal_chat"
    deployment_name: str = Field(..., description="The deployment/model name used in the URL path")
    api_base: str = Field(..., description="Base URL, e.g. https://genai-api-q.rockwell.com")
    api_key: str = Field(..., description="Raw MSAL credential string with XML delimiters")
    api_version: str = Field(default="2023-12-01-preview", description="API version query param")
    base_model: Optional[str] = None


# Discriminated union — Pydantic uses model_type to pick the right class
DeploymentConfig = Annotated[
    Union[AzureDeploymentConfig, MsalDeploymentConfig],
    Field(discriminator="model_type"),
]


class ModelGroupConfig(BaseModel):
    """
    A logical group of deployments that the multiplexer load-balances across.

    group_name corresponds to the model_type value from the llm_configs table
    (e.g. 'chat', 'embedding', 'msal_chat').
    """

    group_name: str = Field(..., description="Logical name matching model_type (e.g. 'chat')")
    deployments: List[DeploymentConfig]


class MultiplexerConfig(BaseModel):
    """Global configuration for the Aos Multiplexer."""

    groups: List[ModelGroupConfig]