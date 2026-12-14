"""
Table utility class for Events table operations
"""

import logging
from typing import Any

from sqlalchemy import and_
from sqlalchemy.orm import Session

from src.db.psql.schemas.builder.models import Events

logger = logging.getLogger(__name__)


class TableEvents:
    """
    Table utility class for handling operations on the Events table.
    """

    def __init__(self, session: Session):
        """Initialize TableEvents with a SQLAlchemy session."""
        self.session = session
        self.table = Events

    def insert_record(self, record_data: dict[str, Any]) -> bool:
        """Insert a new event record"""
        try:
            event = Events(**record_data)
            self.session.add(event)
            self.session.commit()
            return True
        except Exception as e:
            self.session.rollback()
            logger.exception(f"Error inserting event record: {str(e)}")
            return False

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        """Get a single event by ID"""
        try:
            event = (
                self.session.query(Events).filter(Events.event_id == event_id).first()
            )
            if event:
                return {
                    "event_id": event.event_id,
                    "template_id": event.template_id,
                    "project_id": event.project_id,
                    "category_id": event.category_id,
                    "title": event.title,
                    "description": event.description,
                    "status": event.status,
                    "priority": event.priority,
                    "source": event.source,
                    "created_at": event.created_at,
                    "updated_at": event.updated_at,
                }
            return None
        except Exception as e:
            logger.exception(f"Error getting event: {str(e)}")
            return None

    def get_paginated_events(
        self,
        limit: int = 20,
        offset: int = 0,
        project_id: int | None = None,
        user_id: int | None = None,
        status: str | None = None,
        priority: str | None = None,
        event_id: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Get paginated list of events with filters"""
        try:
            query = self.session.query(Events)

            # Apply filters
            if event_id:
                query = query.filter(Events.event_id == event_id)
            if project_id:
                query = query.filter(Events.project_id == project_id)
            if user_id:
                query = query.filter(Events.user_id == user_id)
            if status:
                query = query.filter(Events.status == status)
            if priority:
                query = query.filter(Events.priority == priority)

            # Get total count
            total_count = query.count()

            # Apply pagination
            events = (
                query.order_by(Events.created_at.desc())
                .offset(offset)
                .limit(limit)
                .all()
            )

            # Convert to dict
            result = []
            for event in events:
                result.append(
                    {
                        "event_id": event.event_id,
                        "template_id": event.template_id,
                        "project_id": event.project_id,
                        "category_id": event.category_id,
                        "user_id": event.user_id,
                        "title": event.title,
                        "description": event.description,
                        "status": event.status,
                        "priority": event.priority,
                        "source": event.source,
                        "created_at": event.created_at,
                        "updated_at": event.updated_at,
                    }
                )

            return result, total_count

        except Exception as e:
            logger.exception(f"Error getting paginated events: {str(e)}")
            return [], 0

    def get_most_recent_event(
        self, project_id: int, template_id: int
    ) -> dict[str, Any] | None:
        """Get the most recently created event"""
        try:
            event = (
                self.session.query(Events)
                .filter(
                    and_(
                        Events.project_id == project_id,
                        Events.template_id == template_id,
                    )
                )
                .order_by(Events.created_at.desc())
                .first()
            )

            if event:
                return {
                    "event_id": event.event_id,
                    "template_id": event.template_id,
                    "project_id": event.project_id,
                    "category_id": event.category_id,
                    "title": event.title,
                    "description": event.description,
                    "status": event.status,
                    "priority": event.priority,
                    "source": event.source,
                    "created_at": event.created_at,
                    "updated_at": event.updated_at,
                }
            return None
        except Exception as e:
            logger.exception(f"Error getting most recent event: {str(e)}")
            return None
