"""
Pydantic models for the workflow execution endpoints.
"""

from __future__ import annotations

import enum
from typing import Any

from pydantic import BaseModel, Field


class WorkflowStatus(str, enum.Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    AWAITING_HIL = "AWAITING_HIL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class ExecuteWorkflowRequest(BaseModel):
    title: str = Field(..., description="Human-readable ticket title")
    description: str = Field(
        ..., description="Detailed description / problem statement"
    )
    priority: str | None = Field(
        None, description="Optional priority level (e.g. low / medium / high)"
    )
    metadata: dict[str, Any] | None = Field(
        default_factory=dict,
        description="Extra key-value pairs forwarded to eventhub-be",
    )


class ExecuteWorkflowResponse(BaseModel):
    ticket_id: str
    status: WorkflowStatus
    message: str


class HILOption(BaseModel):
    label: str
    value: str


class HILPayload(BaseModel):
    hil_id: str
    node_id: str
    description: str
    options: list[HILOption] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)
    response_topic: str


class WorkflowStatusResponse(BaseModel):
    ticket_id: str
    status: WorkflowStatus
    submitted_at: str | None = None
    updated_at: str | None = None
    result: Any | None = None
    error: str | None = None
    hil_request: HILPayload | None = None


class HILRespondRequest(BaseModel):
    action: str = Field(..., description="Selected option value or free-text action")
    feedback: str | None = Field(None, description="Optional human feedback")


class HILRespondResponse(BaseModel):
    ticket_id: str
    status: WorkflowStatus
    message: str
