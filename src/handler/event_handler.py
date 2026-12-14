"""
Event handler for managing events and chats
"""

import asyncio
import logging
import os
from datetime import datetime
from typing import Any

import httpx
from sqlalchemy.orm import Session

from src.db.psql.schemas.builder.table_event_chat import TableEventChat
from src.db.psql.schemas.builder.table_event_media import TableEventMedia
from src.db.psql.schemas.builder.table_events import TableEvents

logger = logging.getLogger(__name__)


class EventHandler:
    """
    Handler class to manage event and chat operations.
    """

    def __init__(self, session: Session):
        """Initialize EventHandler with a SQLAlchemy session."""
        self.session = session
        self.events_table = TableEvents(session=session)
        self.event_chat_table = TableEventChat(session=session)
        self.event_media_table = TableEventMedia(session=session)

    async def create_event(
        self,
        template_id: int,
        user_id: int,
        project_id: int,
        status: str | None = "in-progress",
        category_id: int | None = None,
    ) -> int | dict[str, Any]:
        """
        Create a new event.

        Args:
            template_id: The template ID
            user_id: User ID creating the event
            project_id: Application ID
            status: Status of the event
            category_id: Optional category ID for context loading

        Returns:
            Event ID on success, or error dictionary on failure
        """
        try:
            if not template_id or not user_id or not project_id:
                return {
                    "status": "error",
                    "content": "Missing required parameters: template_id, user_id, and project_id are required",
                }

            # Create event with a simple title
            title = f"Event {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            source = "Standalone App"

            # Create ticket before event
            service_base = (
                os.getenv("AOS-SERVICE", os.getenv("KIVOR-SERVICE"))
                or os.getenv("AOS_SERVICE", os.getenv("KIVOR_SERVICE"))
                or "http://localhost:8085"
            )
            service_base = service_base.rstrip("/")
            url = f"{service_base}/api/ticket/add"
            payload = {
                "app_id": project_id,
                "created_by": user_id,
                "title": title,
                "description": "",
                "category": "Standalone App",
                "priority": "medium",
                "status": "chat",
            }

            try:
                async with httpx.AsyncClient(timeout=10) as client:
                    response = await client.post(url, json=payload)
                    response.raise_for_status()
                    ticket_response = response.json()
                ticket_id = (ticket_response.get("data") or {}).get("ticket_id")
                if not ticket_id:
                    return {
                        "status": "error",
                        "content": "Failed to create ticket: missing ticket_id",
                    }
            except Exception as exc:
                logger.exception(f"Failed to create ticket via {url}: {exc}")
                return {"status": "error", "content": "Failed to create ticket"}

            new_event = {
                "project_id": project_id,
                "template_id": template_id,
                "app_id": template_id,
                "user_id": user_id,
                "title": title,
                "description": None,
                "ticket_id": ticket_id,
                "status": status,
                "priority": "medium",
                "source": source,
                "category_id": category_id,
            }

            success = self.events_table.insert_record(new_event)

            if success:
                # Get the most recent event we just created
                most_recent_event = self.events_table.get_most_recent_event(
                    project_id, template_id
                )

                if most_recent_event:
                    event_id = most_recent_event.get("event_id")
                    logger.info(
                        f"Successfully created event with ID: {event_id} for user: {user_id}"
                    )
                    return event_id
                else:
                    logger.error("Failed to retrieve created event ID")
                    return {
                        "status": "partial_success",
                        "content": "Event created but failed to retrieve ID",
                    }
            else:
                logger.error("Failed to create event - database error")
                return {
                    "status": "error",
                    "content": "Failed to create event - database error",
                }

        except Exception as e:
            logger.exception(f"Error creating event: {str(e)}")
            return {"status": "error", "content": f"Error creating event: {str(e)}"}

    async def get_paginated_events(
        self,
        limit: int = 20,
        offset: int = 0,
        project_id: int | None = None,
        user_id: int | None = None,
        status: str | None = None,
        priority: str | None = None,
        event_id: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Get paginated list of events with optional filters.

        Returns:
            Tuple of (list of events, total count)
        """

        def _sync():
            try:
                events, total_count = self.events_table.get_paginated_events(
                    limit=limit,
                    offset=offset,
                    project_id=project_id,
                    user_id=user_id,
                    status=status,
                    priority=priority,
                    event_id=event_id,
                )

                return events, total_count

            except Exception as e:
                logger.exception(f"Error getting paginated events: {str(e)}")
                return [], 0

        return await asyncio.to_thread(_sync)

    async def get_event_chats(
        self,
        event_id: int,
        limit: int = 50,
        offset: int = 0,
        user_id: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Get chat messages for an event.

        Returns:
            Tuple of (list of chats, total count)
        """

        def _sync():
            try:
                # Redis read-through cache: pages only change on writes,
                # which invalidate via _invalidate_chat_cache. Fail-open.
                from src.utility.event_chat_cache import (
                    get_cached_chats,
                    set_cached_chats,
                )

                cached = get_cached_chats(event_id, user_id, limit, offset)
                if cached is not None:
                    return cached

                chats = self.event_chat_table.get_event_chats(
                    event_id=event_id, limit=limit, offset=offset, user_id=user_id
                )

                total_count = self.event_chat_table.get_chat_count(
                    event_id=event_id, user_id=user_id
                )

                set_cached_chats(event_id, user_id, limit, offset, chats, total_count)
                return chats, total_count

            except Exception as e:
                logger.exception(f"Error getting event chats: {str(e)}")
                return [], 0

        return await asyncio.to_thread(_sync)

    def _invalidate_chat_cache(
        self, event_id: int | None = None, chat_id: int | None = None
    ) -> None:
        """Drop the Redis chat-list cache for an event; fail-open."""
        try:
            from src.utility.event_chat_cache import invalidate_event_chats

            if event_id is None and chat_id is not None:
                record = self.event_chat_table.get_record("id", chat_id)
                event_id = (record or {}).get("event_id")
            if event_id is not None:
                invalidate_event_chats(event_id)
        except Exception:
            logger.exception(
                f"Chat cache invalidation failed event_id={event_id} chat_id={chat_id}"
            )

    async def save_interaction_minimal(
        self, event_id: int, user_id: int, project_id: int, query: str
    ) -> int:
        """
        Save minimal interaction record immediately to get chat_id fast.
        This is used for quick response times - full response data is added later via background task.

        Args:
            event_id (int): The event ID this chat is associated with
            user_id (int): ID of the user
            project_id (int): ID of the application
            query (str): User's query/question

        Returns:
            int: The ID of the created chat record

        Raises:
            Exception: If the save operation fails
        """

        def _sync():
            try:
                # Validate event exists
                event = self.events_table.get_event(event_id)
                if not event:
                    raise ValueError(f"Event with ID {event_id} not found")

                # Save minimal record with placeholder response
                record = {
                    "event_id": event_id,
                    "user_id": user_id,
                    "project_id": project_id,
                    "user_question": query,
                    "agent_response": {
                        "status": "processing",
                        "text_response": {"format": "text", "data": "Processing..."},
                        "chart_response": {},
                        "diagram_response": {},
                        "image_response": {},
                    },
                }
                success = self.event_chat_table.insert_record(record)

                if not success:
                    raise RuntimeError("Failed to insert minimal interaction record")

                # Get the chat_id immediately
                chat_id = self.event_chat_table.get_last_added_record(event_id)

                if not chat_id:
                    raise RuntimeError("Failed to retrieve chat_id after insert")

                logger.info(
                    f"Saved minimal interaction with chat_id={chat_id} for event={event_id}"
                )
                self._invalidate_chat_cache(event_id=event_id)
                return chat_id

            except Exception as e:
                logger.exception(f"Error saving minimal interaction: {str(e)}")
                raise e

        return await asyncio.to_thread(_sync)

    async def enrich_interaction(
        self,
        chat_id: int,
        response: dict[str, Any],
        trace: list[dict[str, Any]] | None = None,
    ) -> bool:
        """
        Enrich an existing chat record with the full agent response.
        This is called as a background task after the minimal record is created.

        Args:
            chat_id (int): The chat record ID to update
            response (Dict[str, Any]): The full agent response data
            trace (list, optional): The run's thinking/plan/tool trace frames

        Returns:
            bool: True if successful, False otherwise
        """

        def _sync():
            try:
                updated_data: dict[str, Any] = {"agent_response": response}
                if trace:
                    updated_data["trace"] = trace
                # Update the record with full response
                success = self.event_chat_table.update_record(
                    condition_column="id",
                    condition_value=chat_id,
                    updated_data=updated_data,
                )

                if success:
                    logger.info(
                        f"Enriched interaction chat_id={chat_id} with full response"
                    )
                    self._invalidate_chat_cache(chat_id=chat_id)
                else:
                    logger.error(f"Failed to enrich interaction chat_id={chat_id}")

                return success

            except Exception as e:
                logger.exception(
                    f"Error enriching interaction chat_id={chat_id}: {str(e)}"
                )
                return False

        return await asyncio.to_thread(_sync)

    async def update_chat_feedback(self, chat_id: int, feedback: bool) -> bool:
        """
        Update feedback for a specific chat message.

        Args:
            chat_id (int): ID of the chat message to update feedback for
            feedback (bool): Feedback value to set (True for like, False for dislike)

        Returns:
            bool: True if feedback was updated successfully, False otherwise
        """

        def _sync():
            try:
                success = self.event_chat_table.update_record(
                    "id", chat_id, {"user_feedback": feedback}
                )
                if not success:
                    logger.error(f"Failed to update feedback for chat {chat_id}")
                    return False
                logger.info(f"Updated feedback for chat {chat_id} to {feedback}")
                return True
            except Exception as e:
                logger.exception(f"Error updating chat feedback: {str(e)}")
                return False

        return await asyncio.to_thread(_sync)

    async def pin_chat_message(self, chat_id: int, status: bool) -> bool:
        """
        Pin or unpin a specific chat message.

        Args:
            chat_id (int): ID of the chat message to pin/unpin
            status (bool): True to pin the message, False to unpin

        Returns:
            bool: True if the chat message was updated successfully, False otherwise
        """

        def _sync():
            try:
                success = self.event_chat_table.update_record(
                    "id", chat_id, {"is_pinned": status}
                )
                if not success:
                    logger.error(f"Failed to pin chat message with ID {chat_id}")
                    return False
                logger.info(
                    f"{'Pinned' if status else 'Unpinned'} chat message with ID {chat_id}"
                )
                return True
            except Exception as e:
                logger.exception(f"Error pinning chat message {chat_id}: {str(e)}")
                return False

        return await asyncio.to_thread(_sync)

    async def get_pinned_chats_by_user(
        self, user_id: int, limit: int = 50, offset: int = 0
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Get paginated pinned chat messages for a specific user across all events.
        Only fetches records where is_pinned is True.

        Args:
            user_id (int): ID of the user to get pinned chats for
            limit (int): Maximum number of records to return
            offset (int): Number of records to skip

        Returns:
            Tuple[List[Dict[str, Any]], int]: List of pinned chat messages and total count
        """

        def _sync():
            try:
                # Get pinned chats from the table with DB-level limit and offset
                chats = self.event_chat_table.get_pinned_chats_by_user(
                    user_id=user_id, limit=limit, offset=offset
                )

                # Get total count of pinned chats for this user
                total_count = self.event_chat_table.count_pinned_chats_by_user(user_id)

                logger.info(
                    f"Retrieved {len(chats)} pinned chats for user {user_id}, total: {total_count}"
                )
                return chats, total_count

            except Exception as e:
                logger.exception(
                    f"Error fetching pinned chats for user {user_id}: {str(e)}"
                )
                return [], 0

        return await asyncio.to_thread(_sync)

    async def refresh_media_presigned_url(self, media_id: int) -> dict[str, Any]:
        """
        Refresh the media URL for a media file.

        This method:
        1. Fetches the media record from database
        2. Returns the existing stored URL for ADLS-backed media
        3. Updates the database with the normalized URL

        Args:
            media_id: The ID of the media file to refresh

        Returns:
            Dict with status, message, and updated media information
        """

        def _sync():
            try:
                from src.utility.json_parser import AgentResponseParser

                # Fetch media record from database
                media = self.event_media_table.get_media_by_id(media_id)

                if not media:
                    return {
                        "status": "failed",
                        "message": f"Media with ID {media_id} not found",
                    }

                if not media.media_url:
                    return {
                        "status": "failed",
                        "message": f"Media with ID {media_id} does not have a stored URL",
                    }

                new_url = AgentResponseParser.fix_url_path(media.media_url)

                # Update database with new URL
                success = self.event_media_table.update_media_url(media_id, new_url)

                if not success:
                    return {
                        "status": "failed",
                        "message": "Failed to update media URL in database",
                    }

                logger.info(f"Successfully refreshed media URL for media_id={media_id}")

                return {
                    "status": "success",
                    "message": "Media URL refreshed successfully",
                    "data": {
                        "media_id": media_id,
                        "new_url": new_url,
                        "expires_in_days": 7,
                    },
                }

            except Exception as e:
                logger.exception(f"Error refreshing media URL: {str(e)}")
                return {
                    "status": "failed",
                    "message": f"Failed to refresh media URL: {str(e)}",
                }

        return await asyncio.to_thread(_sync)


"""
Pydantic models for API requests and responses
"""
