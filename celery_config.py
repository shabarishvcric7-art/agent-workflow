"""
Celery configuration for standalone application
"""

from dotenv import load_dotenv

load_dotenv()

import multiprocessing
import os

from celery import Celery

from src.db.redis_connection import redis_url

# Set multiprocessing start method to 'spawn' for compatibility
try:
    if multiprocessing.get_start_method(allow_none=True) != "spawn":
        multiprocessing.set_start_method("spawn")
except Exception as e:
    print(f"Multiprocessing setup warning: {e}")

# Redis configuration from environment
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = os.getenv("REDIS_PORT", "6379")
REDIS_DB = os.getenv("REDIS_CELERY_DB", "0")
REDIS_URI = redis_url(REDIS_HOST, REDIS_PORT, REDIS_DB)

# Celery app
celery_app = Celery(
    "standalone_app", broker=REDIS_URI, backend=REDIS_URI, include=["celery_tasks"]
)

# Celery configuration
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    worker_concurrency=4,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    broker_connection_retry_on_startup=True,
    # Configure task queues
    task_queues={
        "interactionQueue": {
            "exchange": "tasks_exchange",
            "routing_key": "interactionQueue",
        },
        "summarizationQueue": {
            "exchange": "tasks_exchange",
            "routing_key": "summarizationQueue",
        },
        "stateCompressionQueue": {
            "exchange": "tasks_exchange",
            "routing_key": "stateCompressionQueue",
        },
    },
    # Default queue configuration
    task_default_queue="interactionQueue",
    task_default_exchange="tasks_exchange",
    task_default_exchange_type="direct",
    task_default_routing_key="interactionQueue",
)
