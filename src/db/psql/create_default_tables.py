"""
Create default tables and initial data for standalone application
"""

import logging
import os

from sqlalchemy import inspect, text
from sqlalchemy.orm import sessionmaker

from src.db.psql.schemas.builder.models import AppUser, Base
from src.utility.auth import hash_password

# --- String constants (SonarQube S1192) ---
_COL_TEXT_DEFAULT_EMPTY = "TEXT DEFAULT '' NOT NULL"
_COL_INT_DEFAULT_1 = "INTEGER DEFAULT 1 NOT NULL"
_COL_TS_DEFAULT_NOW = "TIMESTAMP DEFAULT NOW() NOT NULL"

logger = logging.getLogger(__name__)


def _ensure_database_exists(engine_obj):
    """
    Creates the target database if it does not already exist.
    Connects to the 'postgres' system database to issue CREATE DATABASE.
    """
    from sqlalchemy import create_engine

    url = engine_obj.url
    db_name = url.database
    # Build connection URL pointing at the postgres system database
    system_url = url.set(database="postgres")
    system_engine = create_engine(system_url, isolation_level="AUTOCOMMIT")
    try:
        with system_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": db_name},
            ).fetchone()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{db_name}"'))
                logger.info(f"Database '{db_name}' created")
            else:
                logger.info(f"Database '{db_name}' already exists")
    finally:
        system_engine.dispose()


def create_default_psql_dependencies(engine_obj):
    """
    Creates necessary schemas and tables with default data.

    Args:
        engine_obj: SQLAlchemy engine instance
    """
    try:
        db_url = str(engine_obj.url)
        if "postgresql" in db_url:
            _ensure_database_exists(engine_obj)

            import os

            agent_schema_name = (
                os.getenv("DB_SCHEMA")
                or os.getenv("POSTGRES_AGENT_SCHEMA")
                or os.getenv("AGENT_SCHEMA")
                or "public"
            )
            auth_schema_name = (
                os.getenv("POSTGRES_AUTH_SCHEMA")
                or os.getenv("AUTH_SCHEMA")
                or "auth_schema"
            )

            with engine_obj.begin() as connection:
                for schema_name in {agent_schema_name, auth_schema_name}:
                    if schema_name != "public":
                        connection.execute(
                            text(f"CREATE SCHEMA IF NOT EXISTS {schema_name}")
                        )
                        logger.info(f"Schema '{schema_name}' created or already exists")

        # Create all tables
        Base.metadata.create_all(bind=engine_obj)
        logger.info("All database tables created successfully")

        # Add columns for tables that already existed before this export version.
        align_existing_tables(engine_obj)

        # Insert default data if needed
        insert_default_data(engine_obj)

    except Exception as e:
        logger.exception(f"Error creating default tables: {e}")
        raise


def align_existing_tables(engine_obj):
    """Add standalone-app columns to existing tables because create_all does not alter tables."""
    agent_schema_name = (
        os.getenv("DB_SCHEMA")
        or os.getenv("POSTGRES_AGENT_SCHEMA")
        or os.getenv("AGENT_SCHEMA")
        or "public"
    )
    auth_schema_name = (
        os.getenv("POSTGRES_AUTH_SCHEMA") or os.getenv("AUTH_SCHEMA") or "auth_schema"
    )
    table_columns = {
        "events": {
            "template_id": "INTEGER",
            "app_id": _COL_INT_DEFAULT_1,
            "project_id": "INTEGER",
            "user_id": "INTEGER",
            "category_id": "INTEGER",
            "title": "VARCHAR DEFAULT 'Chat Session' NOT NULL",
            "description": "TEXT",
            "ticket_id": "VARCHAR",
            "status": "VARCHAR DEFAULT 'open' NOT NULL",
            "priority": "VARCHAR DEFAULT 'medium' NOT NULL",
            "source": "VARCHAR DEFAULT 'standalone' NOT NULL",
            "created_at": _COL_TS_DEFAULT_NOW,
            "updated_at": _COL_TS_DEFAULT_NOW,
        },
        "event_chat": {
            "event_id": "INTEGER",
            "user_id": _COL_INT_DEFAULT_1,
            "project_id": _COL_INT_DEFAULT_1,
            "app_id": _COL_INT_DEFAULT_1,
            "user_question": "TEXT DEFAULT 'Summarize' NOT NULL",
            "agent_response": "JSONB",
            "user_feedback": "BOOLEAN",
            "is_pinned": "BOOLEAN DEFAULT FALSE NOT NULL",
            "chat_type": "VARCHAR DEFAULT 'chat' NOT NULL",
            "created_at": _COL_TS_DEFAULT_NOW,
        },
        "event_media": {
            "event_id": "INTEGER",
            "media_name": "VARCHAR DEFAULT 'media' NOT NULL",
            "media_type": "VARCHAR DEFAULT 'file' NOT NULL",
            "media_url": _COL_TEXT_DEFAULT_EMPTY,
            "uploaded_at": _COL_TS_DEFAULT_NOW,
        },
        "agent_interaction": {
            "template_id": "VARCHAR DEFAULT '1' NOT NULL",
            "event_id": "VARCHAR",
            "interaction_content": _COL_TEXT_DEFAULT_EMPTY,
            "is_summary": "BOOLEAN DEFAULT FALSE",
            "summary_of_runs": "TEXT",
            "created_at": "TIMESTAMP DEFAULT NOW()",
            "updated_at": "TIMESTAMP DEFAULT NOW()",
        },
        "users": {
            "username": "VARCHAR DEFAULT 'admin' NOT NULL",
            "email": "VARCHAR",
            "full_name": "VARCHAR",
            "password_hash": "TEXT",  # NOSONAR
            "is_active": "BOOLEAN DEFAULT TRUE NOT NULL",
            "created_at": _COL_TS_DEFAULT_NOW,
            "updated_at": _COL_TS_DEFAULT_NOW,
        },
        "workspaces": {
            "user_id": _COL_INT_DEFAULT_1,
            "project_id": "INTEGER",
            "app_id": _COL_INT_DEFAULT_1,
            "template_id": "INTEGER",
            "event_id": "INTEGER",
            "name": "VARCHAR DEFAULT 'Workspace' NOT NULL",
            "description": "TEXT",
            "context": "JSONB",
            "is_active": "BOOLEAN DEFAULT TRUE NOT NULL",
            "created_at": _COL_TS_DEFAULT_NOW,
            "updated_at": _COL_TS_DEFAULT_NOW,
        },
    }

    inspector = inspect(engine_obj)
    with engine_obj.begin() as connection:
        for table_name, column_defs in table_columns.items():
            schema_name = (
                auth_schema_name if table_name == "users" else agent_schema_name
            )
            if not inspector.has_table(table_name, schema=schema_name):
                continue
            existing_columns = {
                column["name"]
                for column in inspector.get_columns(table_name, schema=schema_name)
            }
            qualified_table = (
                f"{schema_name}.{table_name}" if schema_name != "public" else table_name
            )
            for column_name, ddl in column_defs.items():
                if column_name not in existing_columns:
                    connection.execute(
                        text(
                            f"ALTER TABLE {qualified_table} ADD COLUMN {column_name} {ddl}"
                        )
                    )
                    logger.info(
                        "Added missing column '%s' to %s", column_name, qualified_table
                    )


def insert_default_data(engine_obj):
    """
    Insert any default data needed for the application.
    This is a placeholder - customize based on your needs.

    Args:
        engine_obj: SQLAlchemy engine instance
    """
    SessionLocal = sessionmaker(bind=engine_obj)
    session = SessionLocal()

    try:
        default_username = os.getenv("APP_DEFAULT_USERNAME", "admin")
        default_password = os.getenv("APP_DEFAULT_PASSWORD", "")
        default_email = os.getenv("APP_DEFAULT_EMAIL", "admin@example.com")

        # f093: APP_DEFAULT_PASSWORD defaulted to "" and the account was seeded
        # active with hash_password("") -- and verify_password happily matches
        # PBKDF2 of the empty string, LoginRequest has no min_length, and login
        # is exposed on three route aliases. So `admin` with an empty password
        # authenticated on every stock export and got a token labelled Admin.
        # The variable appears exactly once in the whole template (here), with
        # no .env.example entry and no startup refusal.
        #
        # Seed nothing rather than seed something anyone can log into.
        if not default_password:
            logger.warning(
                "APP_DEFAULT_PASSWORD is not set - skipping creation of the "
                "default '%s' account. Set it to a strong password to seed an "
                "initial administrator.",
                default_username,
            )
            return

        existing_user = (
            session.query(AppUser).filter(AppUser.username == default_username).first()
        )
        if not existing_user:
            session.add(
                AppUser(
                    username=default_username,
                    email=default_email,
                    full_name=os.getenv("APP_DEFAULT_FULL_NAME", "Default Admin"),
                    password_hash=hash_password(default_password),
                    is_active=True,
                )
            )
            logger.info("Default standalone app user created: %s", default_username)
        else:
            logger.info(
                "Default standalone app user already exists: %s", default_username
            )

        session.commit()

    except Exception as e:
        session.rollback()
        logger.exception(f"Error inserting default data: {e}")
    finally:
        session.close()
