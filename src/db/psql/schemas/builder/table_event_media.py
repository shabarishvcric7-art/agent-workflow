"""
Table utility class for EventMedia table operations
"""

import logging

from sqlalchemy.orm import Session

from src.db.psql.schemas.builder.models import EventMedia
from src.utility.postgres_util import SqlAlchemyUtil

logger = logging.getLogger(__name__)


class TableEventMedia(SqlAlchemyUtil[EventMedia]):
    """
    Table utility class for handling operations on the EventMedia table.
    Provides methods for CRUD operations with proper error handling.
    """

    def __init__(self, session: Session):
        """Initialize TableEventMedia with a SQLAlchemy session."""
        super().__init__(session=session, table=EventMedia)

    def get_media_by_id(self, media_id: int) -> EventMedia | None:
        """
        Get a single media record by ID.

        Args:
            media_id: The media record ID to fetch

        Returns:
            EventMedia object if found, None otherwise
        """
        try:
            media = (
                self.session.query(EventMedia).filter(EventMedia.id == media_id).first()
            )

            if media:
                logger.info(f"Retrieved media record {media_id}")
            else:
                logger.warning(f"Media record {media_id} not found")

            return media

        except Exception as e:
            logger.exception(f"Error fetching media {media_id}: {str(e)}")
            return None

    def update_media_url(self, media_id: int, new_url: str) -> bool:
        """
        Update the media URL for a specific media record.

        Args:
            media_id: The media record ID to update
            new_url: The new presigned URL

        Returns:
            True if successful, False otherwise
        """
        try:
            media = (
                self.session.query(EventMedia).filter(EventMedia.id == media_id).first()
            )

            if not media:
                logger.error(f"Media record {media_id} not found")
                return False

            media.media_url = new_url
            self.session.commit()
            logger.info(f"Updated media URL for record {media_id}")
            return True

        except Exception as e:
            logger.exception(f"Error updating media URL for {media_id}: {str(e)}")
            self.session.rollback()
            return False
