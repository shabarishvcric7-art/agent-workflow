"""
Database connection utilities for standalone application
Simplified version without external dependencies
"""

import logging
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from src.db.psql.schemas.builder.models import Base

logger = logging.getLogger(__name__)


# Database configuration from environment
def _build_database_url():
    explicit_url = os.getenv("DATABASE_URL")
    if explicit_url:
        return explicit_url

    postgres_uri = os.getenv("POSTGRES_URI")
    database_name = (
        os.getenv("POSTGRES_DB_NAME")
        or os.getenv("POSTGRES_DB")
        or os.getenv("K_APPLICATIONS")
        or os.getenv("DATABASE_NAME")
        or os.getenv("DB_NAME")
    )
    if postgres_uri and database_name:
        return f"{postgres_uri.rstrip('/')}/{database_name}"

    return "postgresql://postgres:password@localhost:5432/k_application"


DATABASE_URL = _build_database_url()

# Create engine
engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=3600,
    echo=False,
)

# Create session maker
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Global flag to track if defaults are created
_defaults_created = False


def get_session():
    """
    Get database session for dependency injection
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_database():
    """
    Initialize database - create all tables and default data
    """
    global _defaults_created

    if not _defaults_created:
        try:
            from src.db.psql.create_default_tables import (
                create_default_psql_dependencies,
            )

            create_default_psql_dependencies(engine)
            _defaults_created = True
            logger.info("[DATABASE] Default tables and data created successfully")
        except Exception as e:
            logger.exception(f"[DATABASE] Failed to create default tables: {e}")
            # Fallback to simple table creation
            Base.metadata.create_all(bind=engine)
            _defaults_created = True
            logger.info("[DATABASE] Tables created with fallback method")
