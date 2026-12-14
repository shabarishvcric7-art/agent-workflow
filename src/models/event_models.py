"""
Pydantic models for event-related API endpoints
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class CreateEventRequest(BaseModel):
    """Request model for creating an event"""

    template_id: int = Field(..., description="Template ID")
    user_id: int = Field(..., description="User ID")
    project_id: int = Field(..., description="Application ID")
    status: str | None = Field("in-progress", description="Event status")
    category_id: int | None = Field(None, description="Category ID for context loading")


class CreateEventResponse(BaseModel):
    """Response model for creating an event"""

    status: str
    event_id: int
    message: str


class EventBase(BaseModel):
    """Base model for events"""

    id: int
    project_id: int | None = None
    user_id: int | None = None
    title: str
    description: str | None = None
    ticket_id: str | None = None
    status: str
    priority: str | None = None
    source: str | None = None
    created_at: datetime
    template_id: int | None = None
    updated_at: datetime | None = None
    category_id: int | None = None

    model_config = {"from_attributes": True}


class EventListResponse(BaseModel):
    """Response model for listing events"""

    status: str
    data: list[EventBase]
    metadata: dict[str, Any]


class EventChatMessage(BaseModel):
    """Model for event chat messages"""

    id: int
    event_id: int
    user_id: int | None = None
    username: str | None = None
    message: Any
    # Agent run trace (thinking / plan / tool frames); only on agent messages.
    trace: list[dict[str, Any]] | None = None
    timestamp: datetime | None = None
    is_liked: bool | None = None
    is_pinned: bool = False
    is_system: bool = False
    item_type: str = "chat"

    model_config = {"from_attributes": True}


class EventChatResponse(BaseModel):
    """Response model for listing event chats"""

    status: str
    event_id: int | None = None
    data: list[EventChatMessage]
    metadata: dict[str, Any]


class ChatFeedbackRequest(BaseModel):
    """Request model for updating chat feedback"""

    chat_id: int
    feedback: bool


class ChatFeedbackResponse(BaseModel):
    """Response model for chat feedback operations"""

    status: str
    message: str


class ChatPinRequest(BaseModel):
    """Request model for pinning/unpinning chat messages"""

    chat_id: int
    status: bool
