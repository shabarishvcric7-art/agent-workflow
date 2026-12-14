"""
Celery tasks for background processing in standalone application
"""

from dotenv import load_dotenv

load_dotenv()

import asyncio
import logging

import aiofiles

from celery_config import celery_app
from src.db.psql.database import SessionLocal
from src.db.psql.schemas.builder.models import EventChat, Events
from src.handler.event_handler import EventHandler
from src.utility.redis_util import RedisAgentInteractionUtil

logger = logging.getLogger(__name__)


@celery_app.task(name="enrich_interaction", queue="interactionQueue")
def enrich_interaction(chat_id: int, response_json: dict, trace: list | None = None):
    """
    Celery task to enrich a chat record with full response data.
    This is called after save_interaction_minimal creates the initial record.
    Uses dedicated 'interactionQueue' to avoid collision with agent execution.

    Args:
        chat_id: ID of the chat record
        response_json: Response JSON to enrich
        trace: The run's thinking/plan/tool trace frames (list of dicts)
    """
    session = None
    try:
        session = SessionLocal()
        event_handler = EventHandler(session)

        # Run the async enrichment operation
        result = asyncio.run(
            event_handler.enrich_interaction(
                chat_id=chat_id, response=response_json, trace=trace
            )
        )

        if result:
            logger.info(f"Successfully enriched interaction chat_id={chat_id}")
        else:
            logger.error(f"Failed to enrich interaction chat_id={chat_id}")

        return result

    except Exception as e:
        logger.exception(f"Error in interaction enrichment task: {e}")
        raise
    finally:
        if session:
            session.close()


@celery_app.task(name="compress_state", queue="stateCompressionQueue")
def compress_state(event_id: str, template_id: int, base_prompt: str):
    """
    Celery task to compress conversation state in the background.
    This prevents blocking the WebSocket response while compression occurs.
    Uses dedicated 'stateCompressionQueue' for state management operations.

    Args:
        event_id: Event ID whose state needs to be compressed
        template_id: Template ID (for context)
        base_prompt: Base prompt used in the supervisor
    """
    try:
        logger.info(f"Background state compression started for event {event_id}")

        # Run the async compression operation
        asyncio.run(_compress_state_async(event_id, template_id, base_prompt))

        logger.info(f"Background state compression completed for event {event_id}")

    except Exception as e:
        logger.exception(f"Error in state compression task for event {event_id}: {e}")
        # Don't raise - compression is a best-effort operation


async def _compress_state_async(event_id: str, template_id: int, base_prompt: str):
    _ = base_prompt
    """
    Async helper to perform state compression.

    Args:
        event_id: The event ID whose state needs to be compressed
        template_id: The template ID (for context)
        base_prompt: The base prompt used in the supervisor
    """
    import json
    from pathlib import Path

    from langgraph.checkpoint.memory import MemorySaver

    from src.engine.summarizationEngine import SummarizationEngine

    try:
        # Load configuration
        config_path = Path(__file__).parent / "data" / "template_config.json"
        async with aiofiles.open(config_path, "r", encoding="utf-8") as f:
            app_config = json.loads(await f.read())

        agents_config = app_config.get("agents", [])

        if not agents_config:
            logger.warning(f"No agents found for template {template_id}")
            return

        # Initialize memory saver
        memory_saver = MemorySaver()

        # Get current state
        try:
            config = {"configurable": {"thread_id": str(event_id)}}
            state = memory_saver.get(config)

            if not state:
                logger.info(f"No state found for event {event_id}")
                return

            current_messages = state.get("channel_values", {}).get("messages", [])

            if len(current_messages) <= 10:
                logger.info(
                    f"State for event {event_id} has {len(current_messages)} messages, no compression needed"
                )
                return

            logger.info(
                f"Compressing state for event {event_id}: {len(current_messages)} messages"
            )

            # Compress by summarizing older messages
            # Keep last 5 messages, summarize the rest
            messages_to_keep = current_messages[-5:]
            messages_to_summarize = current_messages[:-5]

            if messages_to_summarize:
                # Generate summary of older messages
                summarization_engine = SummarizationEngine()

                # Extract content from messages
                summary_content = []
                for msg in messages_to_summarize:
                    if hasattr(msg, "content"):
                        summary_content.append(str(msg.content))

                combined_content = "\n\n".join(summary_content)
                summary_result = await summarization_engine.summarize_interactions(
                    combined_content
                )

                if summary_result.get("status") == "success":
                    # Create a summary message
                    from langchain_core.messages import SystemMessage

                    summary_message = SystemMessage(
                        content=f"## Previous Conversation Summary:\n{summary_result['content']}"
                    )

                    # Combine summary with recent messages
                    compressed_messages = [summary_message] + messages_to_keep

                    # Update the state
                    state["channel_values"]["messages"] = compressed_messages
                    memory_saver.put(config, state)

                    logger.info(
                        f"State compressed successfully for event {event_id}: {len(current_messages)} -> {len(compressed_messages)} messages"
                    )
                else:
                    logger.warning(
                        f"Failed to generate summary for compression: {summary_result}"
                    )

        except Exception as state_error:
            logger.exception(
                f"Error accessing state for event {event_id}: {state_error}"
            )

    except Exception as e:
        logger.exception(f"Error in async state compression for event {event_id}: {e}")


@celery_app.task(name="check_and_summarize_interactions", queue="summarizationQueue")
def check_and_summarize_interactions(template_id: str, event_id: str):
    """
    Celery task to check and summarize interactions in the background.
    This prevents blocking the WebSocket response while summarization occurs.
    Summarizes every 5 interactions to keep memory manageable.
    Uses dedicated 'summarizationQueue' for summarization operations.

    Args:
        template_id: The template ID (required for database schema)
        event_id: The event ID to check for summarization
    """
    try:
        from src.engine.summarizationEngine import SummarizationEngine

        # Acquire lock to prevent concurrent summarization
        if not RedisAgentInteractionUtil.acquire_summarization_lock(event_id):
            logger.info(f"Summarization already in progress for {event_id}, skipping")
            return {"status": "skipped", "reason": "lock_held"}

        try:
            # Count non-summary interactions from Redis
            interactions_count = RedisAgentInteractionUtil.count_interactions(event_id)

            if interactions_count >= 5:
                # Get oldest 5 interactions from Redis
                interactions = RedisAgentInteractionUtil.get_oldest_interactions(
                    event_id, 5
                )

                if not interactions:
                    logger.warning(
                        f"No interactions found in Redis for event_id {event_id}"
                    )
                    return {"status": "error", "reason": "no_interactions"}

                # Combine all interaction content into one string
                combined_content = "\n\n".join(
                    [
                        interaction.get("interaction_content", "")
                        for interaction in interactions
                    ]
                )

                # Generate summary using the summarize_interactions method
                summarization_engine = SummarizationEngine()
                summary_result = asyncio.run(
                    summarization_engine.summarize_interactions(combined_content)
                )

                if summary_result["status"] == "success":
                    # Store summary in Redis for faster access
                    RedisAgentInteractionUtil.store_summary(
                        event_id, summary_result["content"]
                    )

                    # Remove summarized interactions from Redis
                    RedisAgentInteractionUtil.remove_interactions(event_id, 5)

                    logger.info(
                        f"Successfully summarized 5 Redis interactions for event_id {event_id}"
                    )
                    return {
                        "status": "success",
                        "event_id": event_id,
                        "summarized_count": 5,
                    }
                else:
                    error_msg = summary_result.get("content", "Unknown error")
                    logger.error(
                        f"Failed to summarize for event_id {event_id}: {error_msg}"
                    )
                    return {"status": "error", "reason": error_msg}
            else:
                logger.debug(
                    f"Only {interactions_count} interactions for event_id {event_id}, skipping summarization"
                )
                return {
                    "status": "skipped",
                    "reason": f"only_{interactions_count}_interactions",
                }

        finally:
            # Always release lock
            RedisAgentInteractionUtil.release_summarization_lock(event_id)

    except Exception as e:
        logger.exception(f"Error in summarization task: {e}")
        # Try to release lock if we have it
        try:
            RedisAgentInteractionUtil.release_summarization_lock(event_id)
        except Exception:
            pass
        raise


@celery_app.task(name="generate_summary")
def generate_summary(event_id: int):
    """
    Background task to generate conversation summary for an event.
    This creates a comprehensive summary of all chat interactions.

    Args:
        event_id: Event ID for the conversation
    """
    session = None
    try:
        session = SessionLocal()

        # Get event and recent chats
        event = session.query(Events).filter(Events.event_id == event_id).first()

        if not event:
            logger.warning(f"Event not found: {event_id}")
            return {"status": "error", "message": "Event not found"}

        chats = (
            session.query(EventChat)
            .filter(EventChat.event_id == event_id)
            .order_by(EventChat.created_at.desc())
            .limit(50)
            .all()
        )

        if not chats:
            logger.info(f"No chats found for event {event_id}")
            return {"status": "success", "message": "No chats to summarize"}

        # Combine chat history
        chat_history = []
        for chat in reversed(chats):
            chat_history.append(f"User: {chat.user_question}")
            if chat.agent_response:
                response_text = chat.agent_response.get("text_response", {}).get(
                    "data", ""
                )
                chat_history.append(f"Agent: {response_text}")

        combined_text = "\n\n".join(chat_history)

        # Generate summary using summarization engine
        from src.engine.summarizationEngine import SummarizationEngine

        summarization_engine = SummarizationEngine()

        summary_result = asyncio.run(summarization_engine.create_report(combined_text))

        if summary_result.get("status") == "success":
            summary_content = summary_result.get("content")

            # Generate title for the summary
            title_result = asyncio.run(
                summarization_engine.generate_title(summary_content)
            )
            title = (
                title_result.get("content", f"Summary for Event {event_id}")
                if title_result.get("status") == "success"
                else f"Summary for Event {event_id}"
            )

            # Update event with summary
            event.description = summary_content
            event.title = title
            session.commit()

            logger.info(
                f"Generated and saved summary for event {event_id} with {len(chats)} chats"
            )

            return {
                "status": "success",
                "event_id": event_id,
                "chats_count": len(chats),
                "summary": summary_content,
                "title": title,
            }
        else:
            logger.error(
                f"Failed to generate summary for event {event_id}: {summary_result}"
            )
            return {
                "status": "error",
                "message": f"Summarization failed: {summary_result.get('content')}",
                "event_id": event_id,
                "chats_count": len(chats),
            }

    except Exception as e:
        logger.exception(f"Failed to generate summary: {e}")
        return {"status": "error", "message": str(e)}
    finally:
        if session:
            session.close()
