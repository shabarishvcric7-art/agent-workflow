"""
Table utility class for EventChat table operations
"""

import logging
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from src.db.psql.schemas.builder.models import EventChat
from src.utility.postgres_util import QueryType, SqlAlchemyUtil

_ERR_EVENT_ID_MISSING = "Column 'event_id' does not exist in the EventChat table"
_ERR_IS_PINNED_MISSING = "Column 'is_pinned' does not exist in the EventChat table"

logger = logging.getLogger(__name__)


class TableEventChat(SqlAlchemyUtil[EventChat]):
    """
    Table utility class for handling operations on the EventChat table.
    Provides methods for CRUD operations with proper error handling.
    """

    def __init__(self, session: Session):
        """Initialize TableEventChat with a SQLAlchemy session."""
        super().__init__(session=session, table=EventChat)

    def delete_record(self, condition_column: str, condition_value: Any):
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            if condition_column in table_columns:
                column = table_columns[condition_column]

                if isinstance(condition_value, str):
                    where_conditions.append(column.ilike(f"%{condition_value}%"))
                elif isinstance(condition_value, (int, float, datetime)):
                    where_conditions.append(column == condition_value)
                elif isinstance(condition_value, list):
                    where_conditions.append(column.in_(condition_value))
            else:
                raise ValueError(
                    f"Column '{condition_column}' does not exist in the table."
                )

            self.delete(where_conditions=where_conditions)
            return True

        except Exception as e:
            logger.exception(f"Error deleting record: {str(e)}")
            return False

    def update_record(
        self, condition_column: str, condition_value: Any, updated_data: dict[str, Any]
    ):
        """Update record(s) matching the condition with new data"""
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            if condition_column in table_columns:
                column = table_columns[condition_column]

                if isinstance(condition_value, str):
                    where_conditions.append(column.ilike(f"%{condition_value}%"))
                elif isinstance(condition_value, (int, float, datetime)):
                    where_conditions.append(column == condition_value)
                elif isinstance(condition_value, list):
                    where_conditions.append(column.in_(condition_value))
            else:
                raise ValueError(
                    f"Column '{condition_column}' does not exist in the table."
                )

            self.update_with_where(where_conditions=where_conditions, data=updated_data)
            return True

        except Exception as e:
            logger.exception(f"Error updating record: {str(e)}")
            return False

    def insert_record(self, record_data: dict[str, Any]) -> bool:
        """Insert a new chat record"""
        try:
            from datetime import timezone

            table_columns = {col.name: col for col in self.table.__table__.columns}

            insert_data = {}
            for key, value in record_data.items():
                if key in table_columns:
                    insert_data[key] = value

            # Explicitly set created_at if not provided to avoid server timestamp delays
            if "created_at" not in insert_data or insert_data["created_at"] is None:
                insert_data["created_at"] = datetime.now(timezone.utc)

            # Use only columns that actually exist in the table as conflict keys.
            # The EventChat table defines `id` as the primary key, so use that for upsert.
            self.upsert(insert_data, primary_keys=["id"])
            return True

        except Exception as e:
            logger.exception(f"Error inserting record: {str(e)}")
            return False

    def get_paginated_records(
        self, filters: dict[str, Any] | None = None, limit: int = 10, offset: int = 0
    ) -> list[dict]:
        """Get paginated records with optional filters"""
        try:
            if filters is None:
                filters = {}

            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            for key, value in filters.items():
                if key in table_columns and value is not None:
                    column = table_columns[key]
                    if isinstance(value, str):
                        where_conditions.append(column.ilike(f"%{value}%"))
                    elif isinstance(value, (int, float, datetime)):
                        where_conditions.append(column == value)
                    elif isinstance(value, list):
                        where_conditions.append(column.in_(value))

            order_by = [self.table.id]

            records = self.select_from_table(
                where_conditions=where_conditions,
                order_by=order_by,
                limit=limit,
                offset=offset,
                return_type=QueryType.JSON,
            )

            return records

        except Exception as e:
            logger.exception(f"Error fetching paginated records: {str(e)}")
            return []

    def get_total_records(
        self,
        filters: dict[str, Any] | None = None,
        exclude_empty_assignee: bool = False,
    ) -> int:
        """Get total count of records with optional filters"""
        try:
            if filters is None:
                filters = {}

            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            for key, value in filters.items():
                if key in table_columns and value is not None:
                    column = table_columns[key]
                    if isinstance(value, str):
                        where_conditions.append(column.ilike(f"%{value}%"))
                    elif isinstance(value, (int, float, datetime)):
                        where_conditions.append(column == value)
                    elif isinstance(value, list):
                        where_conditions.append(column.in_(value))

            if exclude_empty_assignee and "assignee" in table_columns:
                where_conditions.append(table_columns["assignee"] != "")

            total_records = self.select_from_table(
                where_conditions=where_conditions,
                return_count=True,
                return_type=QueryType.JSON,
            )

            return total_records[0] if total_records else 0

        except Exception as e:
            logger.exception(f"Error fetching total record count: {str(e)}")
            return 0

    def get_record(self, condition_column: str, condition_value: Any):
        """Get a single record matching the condition"""
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            if condition_column in table_columns:
                column = table_columns[condition_column]

                if isinstance(condition_value, str):
                    where_conditions.append(column.ilike(f"%{condition_value}%"))
                elif isinstance(condition_value, (int, float, datetime)):
                    where_conditions.append(column == condition_value)
                elif isinstance(condition_value, list):
                    where_conditions.append(column.in_(condition_value))
            else:
                raise ValueError(
                    f"Column '{condition_column}' does not exist in the table."
                )

            record = self.select_from_table(
                where_conditions=where_conditions,
                select_one=True,
                return_type=QueryType.JSON,
            )

            return record

        except Exception as e:
            logger.exception(f"Error fetching record: {str(e)}")
            return None

    def get_event_chats(
        self,
        event_id: int,
        limit: int = 50,
        offset: int = 0,
        user_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Get chat messages for an event"""
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            if "event_id" in table_columns:
                where_conditions.append(self.table.event_id == event_id)
            else:
                logger.error(_ERR_EVENT_ID_MISSING)
                return []

            # Add user_id filter if provided
            if user_id is not None and "user_id" in table_columns:
                where_conditions.append(self.table.user_id == user_id)

            order_by = [self.table.created_at.desc()]  # Most recent chats first

            chats = self.select_from_table(
                where_conditions=where_conditions,
                order_by=order_by,
                limit=limit,
                offset=offset,
                return_type=QueryType.JSON,
            )

            # Add a system flag for messages from agents
            for chat in chats:
                chat["is_system"] = bool(chat.get("agent_response"))

            return chats

        except Exception as e:
            logger.exception(f"Error fetching chats for event {event_id}: {str(e)}")
            return []

    def get_chat_count(self, event_id: int, user_id: int | None = None) -> int:
        """Get total count of chat messages for an event"""
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            if "event_id" in table_columns:
                where_conditions.append(self.table.event_id == event_id)
            else:
                logger.error(_ERR_EVENT_ID_MISSING)
                return 0

            if user_id is not None and "user_id" in table_columns:
                where_conditions.append(self.table.user_id == user_id)

            total_count = self.select_from_table(
                where_conditions=where_conditions,
                return_count=True,
                return_type=QueryType.JSON,
            )

            return total_count[0] if total_count else 0

        except Exception as e:
            logger.exception(f"Error getting chat count: {str(e)}")
            return 0

    def count_event_chats(self, event_id: int) -> int:
        """Count the number of chat messages for a specific event"""
        return self.get_chat_count(event_id)

    def get_negative_feedback_records(
        self, event_id: int, limit: int = 2
    ) -> list[dict[str, Any]]:
        """
        Fetch the last N records where user_feedback is False for a given event.
        Returns the most recent records that received negative feedback.
        """
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            # Filter by event_id
            if "event_id" in table_columns:
                where_conditions.append(self.table.event_id == event_id)
            else:
                logger.error(_ERR_EVENT_ID_MISSING)
                return []

            # Filter by user_feedback = False (explicit negative feedback)
            if "user_feedback" in table_columns:
                where_conditions.append(self.table.user_feedback == False)
            else:
                logger.error(
                    "Column 'user_feedback' does not exist in the EventChat table"
                )
                return []

            # Order by created_at descending to get most recent first
            order_by = [self.table.created_at.desc()]

            records = self.select_from_table(
                where_conditions=where_conditions,
                order_by=order_by,
                limit=limit,
                return_type=QueryType.JSON,
            )

            return records

        except Exception as e:
            logger.exception(
                f"Error fetching negative feedback records for event {event_id}: {str(e)}"
            )
            return []

    def get_pinned_chats(self, event_id: int) -> list[dict[str, Any]]:
        """
        Fetch all pinned chat records for a specific event.
        Returns all records where is_pinned is True, ordered by created_at descending.
        """
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            # Filter by event_id
            if "event_id" in table_columns:
                where_conditions.append(self.table.event_id == event_id)
            else:
                logger.error(_ERR_EVENT_ID_MISSING)
                return []

            # Filter by is_pinned = True
            if "is_pinned" in table_columns:
                where_conditions.append(self.table.is_pinned == True)
            else:
                logger.error(_ERR_IS_PINNED_MISSING)
                return []

            # Order by created_at descending to get most recent first
            order_by = [self.table.created_at.desc()]

            records = self.select_from_table(
                where_conditions=where_conditions,
                order_by=order_by,
                return_type=QueryType.JSON,
            )

            logger.info(
                f"Retrieved {len(records)} pinned chat records for event {event_id}"
            )
            return records

        except Exception as e:
            logger.exception(
                f"Error fetching pinned chat records for event {event_id}: {str(e)}"
            )
            return []

    def get_pinned_chats_by_user(
        self, user_id: int, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        """
        Get paginated pinned chat messages for a specific user across all events.
        Filters only records where is_pinned is True.

        Args:
            user_id (int): ID of the user to retrieve pinned chats for
            limit (int): Maximum number of records to return
            offset (int): Number of records to skip

        Returns:
            List[Dict[str, Any]]: List of pinned chat messages
        """
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            # Filter by user_id
            if "user_id" in table_columns:
                where_conditions.append(self.table.user_id == user_id)
            else:
                logger.error("Column 'user_id' does not exist in the EventChat table")
                return []

            # Filter by is_pinned = True
            if "is_pinned" in table_columns:
                where_conditions.append(self.table.is_pinned == True)
            else:
                logger.error(_ERR_IS_PINNED_MISSING)
                return []

            # Order by created_at descending to get most recent first
            order_by = [self.table.created_at.desc()]

            chats = self.select_from_table(
                where_conditions=where_conditions,
                order_by=order_by,
                limit=limit,
                offset=offset,
                return_type=QueryType.JSON,
            )

            logger.info(
                f"Retrieved {len(chats)} pinned chats for user {user_id} with limit={limit}, offset={offset}"
            )
            return chats

        except Exception as e:
            logger.exception(
                f"Error fetching pinned chats for user {user_id}: {str(e)}"
            )
            return []

    def count_pinned_chats_by_user(self, user_id: int) -> int:
        """
        Count the number of pinned chat messages for a specific user across all events.

        Args:
            user_id (int): ID of the user to count pinned chats for

        Returns:
            int: Number of pinned chat messages
        """
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            # Filter by user_id
            if "user_id" in table_columns:
                where_conditions.append(self.table.user_id == user_id)
            else:
                logger.error("Column 'user_id' does not exist in the EventChat table")
                return 0

            # Filter by is_pinned = True
            if "is_pinned" in table_columns:
                where_conditions.append(self.table.is_pinned == True)
            else:
                logger.error(_ERR_IS_PINNED_MISSING)
                return 0

            total_count = self.select_from_table(
                where_conditions=where_conditions,
                return_count=True,
                return_type=QueryType.JSON,
            )

            return total_count[0] if total_count else 0

        except Exception as e:
            logger.exception(
                f"Error counting pinned chats for user {user_id}: {str(e)}"
            )
            return 0

    def get_last_added_record(self, event_id: int | None = None) -> int | None:
        """
        Fetch the ID of the most recently added (last created) chat record.
        Can optionally filter by event_id to get the last record for a specific event.
        """
        try:
            table_columns = {col.name: col for col in self.table.__table__.columns}
            where_conditions = []

            # Optionally filter by event_id
            if event_id is not None:
                if "event_id" in table_columns:
                    where_conditions.append(self.table.event_id == event_id)
                else:
                    logger.error(_ERR_EVENT_ID_MISSING)
                    return None

            # Order by created_at descending to get most recent first, then by id descending as secondary sort
            order_by = [self.table.created_at.desc(), self.table.id.desc()]

            record = self.select_from_table(
                where_conditions=where_conditions,
                order_by=order_by,
                limit=1,
                select_one=True,
                return_type=QueryType.JSON,
            )

            if record:
                chat_id = record.get("id")
                logger.info(f"Retrieved last added chat record with id: {chat_id}")
                return chat_id
            else:
                logger.info(
                    "No chat records found"
                    + (f" for event {event_id}" if event_id else "")
                )
                return None

        except Exception as e:
            logger.exception(f"Error fetching last added record: {str(e)}")
            return None
