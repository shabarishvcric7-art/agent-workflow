"""
Redis connection module for standalone application
"""

import os
from urllib.parse import quote

import redis

# Get Redis configuration from environment variables
redis_host = os.getenv("REDIS_HOST", "localhost")
redis_port = int(os.getenv("REDIS_PORT", 6379))
# Only set when the target Redis requires AUTH (the platform's own Redis does;
# the bundle's in-cluster Redis does not).
redis_username = os.getenv("REDIS_USERNAME") or None
redis_password = os.getenv("REDIS_PASSWORD") or None


def redis_url(host: str, port: int | str, db: int | str) -> str:
    """redis:// URL for this app's Redis, carrying the AUTH credentials when set."""
    auth = ""
    if redis_password:
        auth = f"{quote(redis_username or '', safe='')}:{quote(redis_password, safe='')}@"
    return f"redis://{auth}{host}:{port}/{db}"


# Login and auth DB
login_db = redis.Redis(
    host=redis_host,
    port=redis_port,
    db=3,
    username=redis_username,
    password=redis_password,
    decode_responses=True,
)

# Specialized Redis client for agent interactions
agent_interaction_redis = redis.Redis(
    host=redis_host,
    port=redis_port,
    db=7,  # Separate DB for agent interactions
    username=redis_username,
    password=redis_password,
    decode_responses=True,
)

# Specialized Redis client for image caching (multimodal chat)
image_cache_redis = redis.Redis(
    host=redis_host,
    port=redis_port,
    db=8,  # Separate DB for image caching
    username=redis_username,
    password=redis_password,
    decode_responses=True,
)

# Define key constants for agent interactions
INTERACTION_KEY_PREFIX = "agent:interaction:"
SUMMARY_KEY_PREFIX = "agent:summary:"
INTERACTION_TTL = 60 * 60 * 24  # 24 hours
SUMMARY_TTL = 60 * 60 * 24 * 7  # 7 days

# Define key constants for image caching
IMAGE_CACHE_KEY_PREFIX = "event:image:"
IMAGE_CACHE_TTL = 60  # 60 seconds
MAX_IMAGE_CACHE_SIZE = 10 * 1024 * 1024  # 10MB limit for Redis caching
