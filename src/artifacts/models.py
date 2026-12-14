"""Artifact tables, in the builder (AGENT) schema next to the other builder tables.

The models carry their own declarative base so this package can be copied into
another app (the standalone template) without the platform's model registry.
The platform creates them in ``create_default_tables`` with
``__table__.create(checkfirst=True)``, the same way every builder table is
created; ``migrations/20261109_add_html_artifacts.sql`` is the change record.

Types are portable: JSON maps to JSONB on Postgres, the bigserial id to a plain
INTEGER PRIMARY KEY on SQLite, so the unit suite runs on an in-memory database.
"""

import os

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import BYTEA, JSONB
from sqlalchemy.orm import declarative_base


def _schema() -> str | None:
    try:
        from src.config import PostgresSQL  # platform only

        return PostgresSQL.AGENT_SCHEMA or None
    except Exception:
        return os.environ.get("ARTIFACTS_DB_SCHEMA") or os.environ.get("AGENT_SCHEMA") or None


SCHEMA = _schema()

ArtifactBase = declarative_base()

_JSON = JSON().with_variant(JSONB(), "postgresql")
_BIGID = BigInteger().with_variant(Integer(), "sqlite")
_BLOB = LargeBinary().with_variant(BYTEA(), "postgresql")
_TS = DateTime(timezone=True)


def _args(*items):
    return (*items, {"schema": SCHEMA})


class Artifact(ArtifactBase):
    """One artifact: a titled, versioned HTML page owned by one user."""

    __tablename__ = "artifacts"
    __table_args__ = _args(
        Index("ix_artifacts_owner_agent", "owner_user_id", "agent_id", "updated_at"),
        Index("ix_artifacts_owner_template", "owner_user_id", "template_id", "updated_at"),
        Index("ix_artifacts_conversation", "conversation_key"),
        Index("ix_artifacts_template_visibility", "template_id", "visibility", "updated_at"),
        Index(
            "ix_artifacts_expires_live",
            "expires_at",
            postgresql_where=text("NOT is_deleted"),
        ),
    )

    id = Column(String(40), primary_key=True)
    owner_user_id = Column(Integer, nullable=False)
    project_id = Column(Integer, nullable=True)
    # Exactly one of agent_id / template_id / app_slug names the source.
    agent_id = Column(Integer, nullable=True)
    template_id = Column(Integer, nullable=True)
    app_slug = Column(Text, nullable=True)
    conversation_key = Column(Text, nullable=False)
    title = Column(Text, nullable=False)
    description = Column(Text, nullable=True)
    current_version = Column(Integer, nullable=False)
    # 'private' = the creator only; 'workflow' = everyone who can use the
    # workflow it came from (snapshotted from template_definition.artifacts_sharing
    # when the page is made; the creator can switch it).
    visibility = Column(String(16), nullable=False, default="private", server_default=text("'private'"))
    created_by_node = Column(Text, nullable=True)
    expires_at = Column(_TS, nullable=False)
    is_deleted = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    created_at = Column(_TS, nullable=False)
    updated_at = Column(_TS, nullable=False)


class ArtifactVersion(ArtifactBase):
    """One immutable version. The blob at ``blob_path`` is written once."""

    __tablename__ = "artifact_versions"
    __table_args__ = _args(Index("ix_artifact_versions_expires", "expires_at"))

    artifact_id = Column(String(40), primary_key=True)
    n = Column(Integer, primary_key=True, autoincrement=False)
    blob_path = Column(Text, nullable=False)
    bytes = Column(Integer, nullable=False)
    sha256 = Column(String(64), nullable=False)
    created_at = Column(_TS, nullable=False)
    expires_at = Column(_TS, nullable=False)
    # 'aos1' = body content in the AgentOS page format; the shell is added at
    # render. 'legacy' = a full document written before the format existed.
    format = Column(String(16), nullable=False, default="legacy", server_default=text("'legacy'"))


class ArtifactState(ArtifactBase):
    """What the page saved with ``aos.setContext`` (per viewer; owner only in v1)."""

    __tablename__ = "artifact_state"
    __table_args__ = _args()

    artifact_id = Column(String(40), primary_key=True)
    user_id = Column(Integer, primary_key=True, autoincrement=False)
    data = Column(_JSON, nullable=True)
    updated_at = Column(_TS, nullable=False)
    # Set when a turn that was given this state completes; the state is "new"
    # for the next turn's context only when updated_at is later.
    consumed_at = Column(_TS, nullable=True)


class ArtifactInteraction(ArtifactBase):
    """An event from the page (kind 'action') or a message the user sent from it."""

    __tablename__ = "artifact_interactions"
    __table_args__ = _args(
        Index(
            "ix_artifact_interactions_unread",
            "artifact_id",
            "read_at",
            postgresql_where=text("read_at IS NULL"),
        ),
    )

    id = Column(_BIGID, primary_key=True, autoincrement=True)
    artifact_id = Column(String(40), nullable=False)
    version = Column(Integer, nullable=True)
    user_id = Column(Integer, nullable=False)
    kind = Column(String(16), nullable=False)
    name = Column(Text, nullable=True)
    data = Column(_JSON, nullable=True)
    created_at = Column(_TS, nullable=False)
    read_at = Column(_TS, nullable=True)


class ArtifactBlob(ArtifactBase):
    """HTML bodies when ADLS is not configured (``ARTIFACTS_STORAGE=postgres``)."""

    __tablename__ = "artifact_blobs"
    __table_args__ = _args()

    path = Column(Text, primary_key=True)
    content = Column(_BLOB, nullable=False)
    created_at = Column(_TS, nullable=False)


ALL_TABLES = (Artifact, ArtifactVersion, ArtifactState, ArtifactInteraction, ArtifactBlob)


#: Columns added after the tables first shipped: (table, column, DDL type + default).
#: ``create(checkfirst=True)`` never alters an existing table, so each is added here.
ADDED_COLUMNS = (
    ("artifact_versions", "format", "VARCHAR(16) NOT NULL DEFAULT 'legacy'"),
    ("artifacts", "visibility", "VARCHAR(16) NOT NULL DEFAULT 'private'"),
)
#: Indexes on added columns: (name, table, columns).
ADDED_INDEXES = (
    ("ix_artifacts_template_visibility", "artifacts", ("template_id", "visibility", "updated_at")),
)


def _effective_schema(engine) -> str | None:
    """The schema the engine really writes to (tests map SCHEMA to None)."""
    try:
        mapping = (engine.get_execution_options() or {}).get("schema_translate_map") or {}
    except Exception:
        mapping = {}
    return mapping.get(SCHEMA, SCHEMA) if SCHEMA in mapping else SCHEMA


def ensure_columns(engine) -> None:
    """Add the columns in ``ADDED_COLUMNS`` that an existing table lacks. Idempotent."""
    from sqlalchemy import inspect

    schema = _effective_schema(engine)
    inspector = inspect(engine)
    for table, column, ddl in ADDED_COLUMNS:
        try:
            present = {c["name"] for c in inspector.get_columns(table, schema=schema)}
        except Exception:
            continue  # table missing: create_tables just made it with every column
        if column in present:
            continue
        qualified = f'"{schema}"."{table}"' if schema else f'"{table}"'
        guard = "IF NOT EXISTS " if engine.dialect.name == "postgresql" else ""
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {qualified} ADD COLUMN {guard}{column} {ddl}"))
    for name, table, columns in ADDED_INDEXES:
        qualified = f'"{schema}"."{table}"' if schema else f'"{table}"'
        with engine.begin() as conn:
            conn.execute(text(f"CREATE INDEX IF NOT EXISTS {name} ON {qualified} ({', '.join(columns)})"))


def create_tables(engine) -> None:
    """Create every artifact table that is missing (``checkfirst``), then add
    the columns later versions introduced to tables that already existed."""
    for model in ALL_TABLES:
        model.__table__.create(bind=engine, checkfirst=True)
    ensure_columns(engine)
