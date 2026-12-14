"""
Database models for standalone exported template application
Simplified version without external config dependencies
"""

import os

from sqlalchemy import (
    TIMESTAMP,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship

Base = declarative_base()

# Get schema from environment or use default
AGENT_SCHEMA = (
    os.getenv("DB_SCHEMA")
    or os.getenv("POSTGRES_AGENT_SCHEMA")
    or os.getenv("AGENT_SCHEMA")
    or "public"
)
AUTH_SCHEMA = (
    os.getenv("POSTGRES_AUTH_SCHEMA") or os.getenv("AUTH_SCHEMA") or "auth_schema"
)


class Events(Base):
    __tablename__ = "events"
    __table_args__ = {"schema": AGENT_SCHEMA}

    event_id = Column(Integer, primary_key=True, autoincrement=True)
    template_id = Column(Integer, nullable=False)
    app_id = Column(Integer, nullable=False, default=1)
    project_id = Column(Integer, nullable=False)
    user_id = Column(Integer, nullable=True)
    category_id = Column(Integer, nullable=True)
    title = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    ticket_id = Column(String, nullable=True)
    status = Column(String, nullable=False, default="open")
    priority = Column(String, nullable=False, default="medium")
    source = Column(String, nullable=False)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime, server_default=func.now(), onupdate=func.now(), nullable=False
    )

    chats = relationship(
        "EventChat", back_populates="event", cascade="all, delete-orphan"
    )
    media = relationship(
        "EventMedia", back_populates="event", cascade="all, delete-orphan"
    )


class EventChat(Base):
    __tablename__ = "event_chat"
    __table_args__ = {"schema": AGENT_SCHEMA}

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(
        Integer,
        ForeignKey(f"{AGENT_SCHEMA}.events.event_id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id = Column(Integer, nullable=False)
    project_id = Column(Integer, nullable=False)
    app_id = Column(
        Integer, nullable=False, default=1
    )  # Default app ID for backward compatibility
    user_question = Column(Text, nullable=False, default="Summarize")
    agent_response = Column(JSONB, nullable=True)
    # Durable run trace: thinking / todo-plan / tool_start / tool_end frames
    # captured from the SSE stream, stored once the turn completes.
    trace = Column(JSONB, nullable=True)
    user_feedback = Column(Boolean, nullable=True, default=None)
    is_pinned = Column(Boolean, nullable=False, default=False)
    chat_type = Column(String, nullable=False, default="chat")
    created_at = Column(DateTime, server_default=func.now(), nullable=False)

    event = relationship("Events", back_populates="chats")


class EventMedia(Base):
    __tablename__ = "event_media"
    __table_args__ = {"schema": AGENT_SCHEMA}

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(
        Integer,
        ForeignKey(f"{AGENT_SCHEMA}.events.event_id", ondelete="CASCADE"),
        nullable=False,
    )
    media_name = Column(String, nullable=False)
    media_type = Column(String, nullable=False)  # e.g., 'image', 'video', 'document'
    media_url = Column(Text, nullable=False)
    uploaded_at = Column(DateTime, server_default=func.now(), nullable=False)

    event = relationship("Events", back_populates="media")


class AgentInteraction(Base):
    """For storing agent memory/interactions"""

    __tablename__ = "agent_interaction"
    __table_args__ = {"schema": AGENT_SCHEMA}

    id = Column(Integer, primary_key=True, autoincrement=True)
    template_id = Column(String(50), nullable=False, index=True)
    event_id = Column(String(50), nullable=True, index=True)
    interaction_content = Column(Text, nullable=False)
    is_summary = Column(Boolean, default=False)
    summary_of_runs = Column(Text, nullable=True)
    created_at = Column(TIMESTAMP, default=func.now())
    updated_at = Column(TIMESTAMP, default=func.now(), onupdate=func.now())


class AppUser(Base):
    """Local users for the standalone exported application."""

    __tablename__ = "users"
    __table_args__ = {"schema": AUTH_SCHEMA}

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(120), nullable=False, unique=True, index=True)
    email = Column(String(255), nullable=True)
    full_name = Column(String(255), nullable=True)
    password_hash = Column(Text, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime, server_default=func.now(), onupdate=func.now(), nullable=False
    )


class Workspace(Base):
    __tablename__ = "workspaces"
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_user_workspace_name"),
        {"schema": AGENT_SCHEMA},
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, nullable=False, index=True)
    project_id = Column(Integer, nullable=False)
    app_id = Column(Integer, nullable=False, default=1)
    template_id = Column(Integer, nullable=False)
    event_id = Column(
        Integer, ForeignKey(f"{AGENT_SCHEMA}.events.event_id"), nullable=True
    )
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    context = Column(JSONB, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime, server_default=func.now(), onupdate=func.now(), nullable=False
    )

    event = relationship("Events", foreign_keys=[event_id])


# Standalone application package
