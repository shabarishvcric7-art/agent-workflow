"""
Redis utility functions for agent interactions in standalone application
"""

import json
import logging
import time
from typing import Any

from src.db.redis_connection import (
    INTERACTION_KEY_PREFIX,
    INTERACTION_TTL,
    SUMMARY_KEY_PREFIX,
    SUMMARY_TTL,
    agent_interaction_redis,
)

logger = logging.getLogger(__name__)

# Lock configuration for summarization
SUMMARIZATION_LOCK_PREFIX = "summarization_lock:"
LOCK_TTL = 300  # 5 minutes


class RedisAgentInteractionUtil:
    """Utility class for managing agent interactions in Redis"""

    @staticmethod
    def store_interaction(event_id: str, interaction: dict[str, Any]) -> bool:
        """Store an interaction in Redis with max 3 interactions retained"""
        try:
            key = f"{INTERACTION_KEY_PREFIX}{event_id}"
            timestamp = interaction.get("timestamp", int(time.time()))

            # Store as a sorted set with timestamp as score
            serialized = json.dumps(interaction)
            agent_interaction_redis.zadd(key, {serialized: timestamp})

            # Keep only the 3 most recent interactions
            agent_interaction_redis.zremrangebyrank(key, 0, -4)

            agent_interaction_redis.expire(key, INTERACTION_TTL)
            return True
        except Exception as e:
            logger.exception(f"Redis store error: {e}")
            return False

    @staticmethod
    def get_interactions(
        event_id: str, limit: int = 20, skip_locked: bool = True
    ) -> list[dict[str, Any]]:
        """Get recent interactions from Redis, optionally skipping if summarization is in progress"""
        try:
            # Check if summarization is in progress
            if skip_locked:
                lock_key = f"{SUMMARIZATION_LOCK_PREFIX}{event_id}"
                if agent_interaction_redis.exists(lock_key):
                    logger.info(
                        f"Summarization in progress for event {event_id}, returning empty list"
                    )
                    return []

            key = f"{INTERACTION_KEY_PREFIX}{event_id}"
            # Limit to max 3 interactions
            actual_limit = min(limit, 3)
            raw_data = agent_interaction_redis.zrevrange(
                key, 0, actual_limit - 1, withscores=True
            )

            result = []
            for data, score in raw_data:
                interaction = json.loads(data)
                interaction["timestamp"] = score
                result.append(interaction)
            return result
        except Exception as e:
            logger.exception(f"Redis retrieval error: {e}")
            return []

    @staticmethod
    def count_interactions(event_id: str) -> int:
        """Count interactions for an event"""
        try:
            key = f"{INTERACTION_KEY_PREFIX}{event_id}"
            return agent_interaction_redis.zcard(key)
        except Exception as e:
            logger.exception(f"Redis count error: {e}")
            return 0

    @staticmethod
    def get_oldest_interactions(event_id: str, count: int = 5) -> list[dict[str, Any]]:
        """Get oldest interactions for summarization"""
        try:
            key = f"{INTERACTION_KEY_PREFIX}{event_id}"
            # Get oldest entries (lowest scores)
            raw_data = agent_interaction_redis.zrange(
                key, 0, count - 1, withscores=True
            )

            result = []
            for data, score in raw_data:
                interaction = json.loads(data)
                interaction["timestamp"] = score
                result.append(interaction)
            return result
        except Exception as e:
            logger.exception(f"Redis oldest retrieval error: {e}")
            return []

    @staticmethod
    def remove_interactions(event_id: str, count: int = 5) -> bool:
        """Remove oldest interactions after summarization"""
        try:
            key = f"{INTERACTION_KEY_PREFIX}{event_id}"
            # Remove oldest entries (lowest scores)
            agent_interaction_redis.zremrangebyrank(key, 0, count - 1)
            return True
        except Exception as e:
            logger.exception(f"Redis removal error: {e}")
            return False

    @staticmethod
    def store_summary(event_id: str, summary: str) -> bool:
        """Store a summary with max 3 summaries retained"""
        try:
            key = f"{SUMMARY_KEY_PREFIX}{event_id}"
            timestamp = int(time.time())

            summary_obj = {
                "content": summary,
                "created_at": timestamp,
                "is_summary": True,
            }

            serialized = json.dumps(summary_obj)
            agent_interaction_redis.zadd(key, {serialized: timestamp})

            # Keep only the 3 most recent summaries
            agent_interaction_redis.zremrangebyrank(key, 0, -4)

            agent_interaction_redis.expire(key, SUMMARY_TTL)
            return True
        except Exception as e:
            logger.exception(f"Redis summary store error: {e}")
            return False

    @staticmethod
    def get_summaries(event_id: str, limit: int = 3) -> list[dict[str, Any]]:
        """Get cached summaries from Redis (max 3)"""
        try:
            key = f"{SUMMARY_KEY_PREFIX}{event_id}"
            # Limit to max 3 summaries
            actual_limit = min(limit, 3)
            raw_data = agent_interaction_redis.zrevrange(
                key, 0, actual_limit - 1, withscores=True
            )

            result = []
            for data, score in raw_data:
                summary = json.loads(data)
                summary["timestamp"] = score
                result.append(summary)
            return result
        except Exception as e:
            logger.exception(f"Redis summary retrieval error: {e}")
            return []

    @staticmethod
    def acquire_summarization_lock(event_id: str) -> bool:
        """Acquire lock for summarization to prevent race conditions"""
        try:
            key = f"{SUMMARIZATION_LOCK_PREFIX}{event_id}"
            return agent_interaction_redis.set(key, "1", nx=True, ex=LOCK_TTL)
        except Exception as e:
            logger.exception(f"Failed to acquire summarization lock: {e}")
            return False

    @staticmethod
    def release_summarization_lock(event_id: str) -> bool:
        """Release summarization lock"""
        try:
            key = f"{SUMMARIZATION_LOCK_PREFIX}{event_id}"
            agent_interaction_redis.delete(key)
            return True
        except Exception as e:
            logger.exception(f"Failed to release summarization lock: {e}")
            return False
