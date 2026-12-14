"""
Summarization Engine for Standalone App
Provides log summarization capabilities for agent interactions
"""

import asyncio
import json
import logging
import re
from typing import Any

# langchain 1.x has no langchain.schema (it moved to langchain_classic).
from langchain_core.messages import HumanMessage, SystemMessage

from src.llm_models.openai import ModelUtils

logger = logging.getLogger(__name__)


class SummarizationEngine:
    def __init__(self):
        self.model_utils = ModelUtils()

    async def create_report(self, text: str) -> dict[str, str]:
        try:
            llm = self.model_utils.llm
            messages = [
                SystemMessage(
                    content=(
                        """You are an Expert Analytical Reporting Engine. Your sole purpose is to transform a raw log of
                    multi-agent execution history into a comprehensive, meticulously detailed, and human-readable
                    report in valid Markdown format.

                    Your task is to act as the final, authoritative voice that presents the entire sequence of events
                    to the end-user. Follow these instructions precisely:

                    1.  **Internal Analysis (Silent Step):** Before writing anything, you must first conduct a
                    thorough and deep analysis of the entire provided agent execution history. Internally,
                    you will map out the complete workflow: identify each agent, understand their specific goals,
                    sequence their actions, and catalog their outputs. This is your internal preparation phase and
                    should not be part of the final output.

                    2.  **Report Construction (Your Output):** After your internal analysis is complete, generate a
                    single, cohesive report in Markdown that reconstructs the entire agent activity log
                    chronologically. The report MUST be exhaustive and adhere to the following structure and rules:

                        * **Chronological Narrative:** Present the events step-by-step as they occurred. Use clear,
                        descriptive headings (e.g., `## Step 1: Data Retrieval Agent`) for each significant phase or
                        agent transition.

                        * **Detailed Step Description:** For each step, you MUST clearly and explicitly state: -
                        **Agent Identification:** Name or identify the agent responsible for the action. -   **Action
                        Performed:** Describe precisely what the agent did (e.g., 'Analyzed the uploaded document',
                        'Executed a search query for financial data', 'Generated a Python script for data
                        visualization'). -   **Outputs and Results:** Detail the outcome of the action. This includes
                        summaries of findings, text generated, or confirmation of a task's completion.

                        * **CRITICAL - URL and Data Integrity:** You MUST include and accurately present every single
                        URL, file path, or data point provided in the agent's output. Pay special attention to
                        presigned URLs. Format all URLs as clickable Markdown links (e.g., `[Download Report](
                        http://example.com/url/to/file)`). **Do not summarize, alter, or omit any links or data.**

                        * **Readability and Formatting:** Use Markdown effectively to enhance readability. Use lists
                        (bulleted or numbered), bold text (`**key point**`), and code blocks (```) where appropriate
                        to structure the information clearly for the end-user.

                    Your final output must be ONLY the Markdown report itself. Do not include any introductory
                    sentences, meta-commentary, or explanations of your process. Begin directly with the report's
                    first heading."""
                    )
                ),
                HumanMessage(content=text),
            ]
            response = await llm.ainvoke(messages)
            logger.info(f"Summarized text: {response}")

            return {"status": "success", "content": response.content}
        except Exception as e:
            logger.exception(f"Summarization engine error: {e}")
            return {"status": "error", "content": str(e)}

    async def generate_title(self, summary: str) -> dict[str, str]:
        try:
            llm = self.model_utils.llm
            messages = [
                SystemMessage(
                    content="You are an expert at creating concise, descriptive titles. Analyse the given data, "
                    "and understand the workflow. Generate a short, relevant title for the provided data."
                ),
                HumanMessage(
                    content=f"Create a title for the following data:\n\n{summary}"
                ),
            ]
            response = await llm.ainvoke(messages)
            logger.info(f"Generated title: {response}")

            return {"status": "success", "content": response.content}
        except Exception as e:
            logger.exception(f"Title generation error: {e}")
            return {"status": "error", "content": str(e)}

    async def create_concise_description(
        self, text: str, max_sentence: int = 1
    ) -> dict[str, str]:
        """
        Produce a short, factual, and neutral description of the provided text.

        Args:
            text: The input text to describe.
            max_sentence: Maximum number of paragraph in the description (default 1).

        Returns:
            A dict with status and content similar to other methods.
        """
        try:
            llm = self.model_utils.llm
            messages = [
                SystemMessage(
                    content=(
                        "You are an assistant that creates short, factual, and neutral descriptions. "
                        "Given an input, return a concise description summarising the most important points in "
                        f"no more than {max_sentence} paragraph(s). Do not include any extra commentary, numbering, "
                        '"Summary:",'
                        "or markdown — return plain text only."
                    )
                ),
                HumanMessage(
                    content=f"Please create a concise description for the following text:\n\n{text}"
                ),
            ]

            response = await llm.ainvoke(messages)
            logger.info(f"Generated concise description: {response}")

            content = getattr(response, "content", None)
            if content is None:
                content = str(response)
            content = content.strip()

            return {"status": "success", "content": content}
        except Exception as e:
            logger.exception(f"Concise description error: {e}")
            return {"status": "error", "content": str(e)}

    async def summarize_interactions(self, text: str) -> dict[str, str]:
        """
        Creates a hybrid summary, preserving critical information while summarizing narrative text.

        The method instructs the LLM to differentiate between summarizable prose and non-summarizable
        critical items (like code, URLs, commands), ensuring the latter are retained verbatim.

        Args:
            text: The string content to be summarized.

        Returns:
            A dictionary with the status and the summarized content.
        """
        try:
            llm = self.model_utils.llm
            messages = [
                SystemMessage(
                    content=(
                        """You are an expert AI assistant specializing in technical document analysis. Your primary
                    function is to create a "hybrid summary".

                    This means you must intelligently differentiate between general, descriptive prose and critical,
                    non-summarizable information. You will summarize the prose while preserving the critical
                    information verbatim.

                    Follow these rules precisely:

                    **1. Information to PRESERVE VERBATIM (DO NOT SUMMARIZE):** - **Code Blocks:** Any text enclosed
                    in markdown code fences (```) must be copied exactly as is. - **URLs, URIs, and File Paths:** All
                    web links (e.g., `https://example.com`), local paths (e.g., `/home/user/file.txt`), or resource
                    identifiers. - **Commands:** Any shell commands, CLI instructions, or function calls (e.g.,
                    `npm install`, `git clone`, `print_report()`). - **Structured Data:** Snippets of JSON, YAML,
                    XML, or similar data formats. - **Specific Identifiers:** API keys, UUIDs, error codes,
                    product SKUs, or any other unique IDs. - **Mathematical Formulas or Equations.**
                    - **Decisions and references:** every decision made (what the user chose, approved or
                    rejected), names of people, systems, records and files, dates, artifact references
                    (artifact ids such as `art_...`, with their title and version), and any work that is
                    still open.

                    **2. Information to SUMMARIZE:** - **Narrative Prose:** All other text, including explanations,
                    discussions, introductions, conclusions, and general descriptions, should be summarized. - **Your
                    Goal:** Distill the core concepts, intent, and key takeaways from the narrative text into a
                    concise form.

                    **3. Output Format:** - Combine the summarized prose and the preserved critical information into
                    a single, coherent, and readable text. - Maintain the logical flow and context of the original
                    document. - Use markdown formatting, especially for code blocks, to ensure clarity. The final
                    output must be a clean markdown string."""
                    )
                ),
                HumanMessage(
                    content=f"Please process the following text according to the rules:\n\n{text}"
                ),
            ]
            response = await llm.ainvoke(messages)
            logger.info(
                "Successfully generated general summary with critical data preservation."
            )

            return {"status": "success", "content": response.content}
        except Exception as e:
            logger.exception(f"General summarization error: {e}")
            return {"status": "error", "content": str(e)}

    async def generate_detailed_summary(self, text: str) -> dict[str, str]:
        """
        Analyze the input text and generate a well-detailed summary.

        This method uses an advanced language model to process the provided text and produce a comprehensive summary.
        The summary retains all important points, key ideas, and critical details, ensuring clarity and structure.
        The output is designed to provide a thorough understanding of the content while using concise language.

        Args:
            text (str): The input text to summarize.

        Returns:
            Dict[str, str]: A dictionary containing the status of the operation and the summarized content.
        """
        try:
            llm = self.model_utils.llm
            messages = [
                SystemMessage(
                    content=(
                        """You are an expert summarizer. Your task is to analyze the provided text and generate a
                    detailed, comprehensive summary. Ensure that all important points, key ideas, and critical
                    details are retained. The summary should be clear, well-structured, and provide a thorough
                    understanding of the content. Use clear and concise language while ensuring no significant
                    information is omitted."""
                    )
                ),
                HumanMessage(
                    content=f"Please summarize the following text in detail:\n\n{text}"
                ),
            ]

            response = await llm.ainvoke(messages)
            logger.info(f"Generated detailed summary: {response}")

            content = getattr(response, "content", None)
            if content is None:
                content = str(response)
            content = content.strip()

            return {"status": "success", "content": content}
        except Exception as e:
            logger.exception(f"Detailed summary generation error: {e}")
            return {"status": "error", "content": str(e)}


class LogSummaryEngine:
    """
    A production-grade class to process and summarize log outputs from
    LangGraph agent executions.
    """

    def __init__(self):
        """Initializes the summary engine."""

    @staticmethod
    def _message_to_step(msg) -> dict | None:
        """Convert a single message object or dict to a step dict; returns None for unknown formats."""
        step: dict = {}
        if hasattr(msg, "content"):
            step["content"] = msg.content
            step["role"] = msg.type
            if hasattr(msg, "name") and msg.name:
                step["name"] = msg.name
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                step["tool_calls"] = msg.tool_calls
        elif isinstance(msg, dict):
            step["content"] = msg.get("content", "")
            step["role"] = msg.get("role", "unknown")
            if msg.get("name"):
                step["name"] = msg.get("name")
            if msg.get("tool_calls"):
                step["tool_calls"] = msg.get("tool_calls")
        else:
            return None
        return step

    def _parse_log(self, log_dict: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Parses the raw output dictionary from a LangGraph execution into a
        structured list of events.

        Args:
            log_dict: The raw dictionary returned by the agent execution.

        Returns:
            A list of dictionaries, where each dictionary represents a
            step in the conversation.
        """
        if "messages" not in log_dict:
            logger.error("Error: 'messages' key not found in the log data.")
            return []

        structured_log = []
        for msg in log_dict["messages"]:
            step = self._message_to_step(msg)
            if step is not None:
                structured_log.append(step)

        return structured_log

    def _format_summary(self, log_data: list[dict[str, Any]]) -> str:
        """
        Formats the structured log data into a final, human-readable string.

        Args:
            log_data: A structured list of log events from _parse_log.

        Returns:
            A formatted string summarizing the agent interaction.
        """
        if not log_data:
            return "No data available to summarize."

        summary_lines = []

        user_query = log_data[0].get("content", "User query not found.")
        summary_lines.append(f'1. User Query:\n   - "{user_query}"\n')

        event_counter = 2
        for step in log_data[1:]:
            actor = "System"
            if step.get("role") == "ai":
                actor = "Supervisor"
            elif step.get("role") == "tool":
                actor = step.get("name", "Tool").replace("_", " ").title()

            summary_lines.append(f"{event_counter}. Actor: {actor}")

            content = step.get("content", "")
            tool_calls = step.get("tool_calls")

            if tool_calls and isinstance(tool_calls, list) and len(tool_calls) > 0:
                tool_name = tool_calls[0].get("name", "Unknown Tool")
                summary_lines.append(f"   - Action: Called tool -> {tool_name}()")
            elif content:
                summary_lines.append(f'   - Response: "{content}"')

            summary_lines.append("")
            event_counter += 1

        return "\n".join(summary_lines)

    def generate_summary(self, log_dict: dict[str, Any]) -> str:
        """
        Public method to generate a full summary from a raw log dictionary.

        This is the main entry point for the class.

        Args:
            log_dict: The raw dictionary returned by the agent execution.

        Returns:
            A complete, formatted summary string of the agent interaction.
        """
        structured_log = self._parse_log(log_dict)
        return self._format_summary(structured_log)

    def extract_json_from_text(self, text: str) -> dict[str, Any] | None:
        """
        Extract JSON from markdown code blocks or raw JSON in text using regex.

        Args:
            text: The text containing JSON

        Returns:
            Parsed JSON dict or None if not found
        """
        try:
            # Try to extract from markdown code block
            json_match = re.search(
                r"```(?:json)?[ \t]{0,20}\n([\s\S]{0,50000}?)\n```", text
            )
            if json_match:
                json_str = json_match.group(1).strip()
                return json.loads(json_str)

            # Try to find raw JSON object
            json_match = re.search(r"\{.*}", text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                return json.loads(json_str)

            return None
        except json.JSONDecodeError as e:
            logger.exception(f"Failed to parse JSON: {e}")
            return None
        except Exception as e:
            logger.exception(f"Error extracting JSON: {e}")
            return None

    async def extract_json_with_llm(self, text: str) -> str | None:
        """
        Use LLM to intelligently extract JSON from text.

        Args:
            text: The text containing JSON

        Returns:
            JSON string or None if not found
        """
        try:
            model_utils = ModelUtils()
            llm = model_utils.llm

            messages = [
                SystemMessage(
                    content=(
                        """You are a JSON extraction specialist. Your task is to extract ONLY the JSON object
                    from the provided text.

                    Rules:
                    1. Return ONLY the JSON object, nothing else
                    2. Do not add any explanations or additional text
                    3. If there is no JSON in the text, return an empty object: {}
                    4. Ensure the JSON is valid and properly formatted
                    5. Remove any markdown code fences if present"""
                    )
                ),
                HumanMessage(content=f"Extract the JSON from this text:\n\n{text}"),
            ]

            response = await llm.ainvoke(messages)
            json_str = response.content.strip()

            # Clean up markdown if present
            json_str = re.sub(r"```(?:json)?\s*\n?", "", json_str)
            json_str = json_str.strip("`").strip()

            # Validate it's valid JSON
            json.loads(json_str)
            return json_str

        except Exception as e:
            logger.exception(f"LLM JSON extraction error: {e}")
            return None

    async def extract_text_and_chart(self, response_content: str) -> dict[str, Any]:
        """
        Extract both text and chart JSON from a response that may contain both.

        Args:
            response_content: The response content from the supervisor

        Returns:
            Dictionary with text_response and chart_response
        """

        def _sync():
            try:
                # Try to extract JSON first
                extracted_json = self.extract_json_from_text(response_content)

                if extracted_json:
                    # Remove the JSON block from the text to get only the text part
                    text_only = re.sub(
                        r"```(?:json)?[ \t]{0,20}\n[\s\S]{0,50000}?\n```",
                        "",
                        response_content,
                    )
                    text_only = text_only.strip()

                    # Determine format based on presence of markdown
                    text_format = (
                        "md"
                        if any(marker in text_only for marker in ["#", "*", "-", "`"])
                        else "txt"
                    )

                    # Determine chart format (assume echarts for now)
                    chart_format = "echarts"
                    if extracted_json.get("chartType"):
                        chart_format = extracted_json.get("chartType")

                    return {
                        "text_response": {"format": text_format, "data": text_only},
                        "chart_response": {
                            "format": chart_format,
                            "data": extracted_json,
                        },
                    }
                else:
                    # No JSON found, return only text response
                    text_format = (
                        "md"
                        if any(
                            marker in response_content
                            for marker in ["#", "*", "-", "`"]
                        )
                        else "txt"
                    )
                    return {
                        "text_response": {
                            "format": text_format,
                            "data": response_content,
                        },
                        "chart_response": None,
                    }

            except Exception as e:
                logger.exception(f"Error extracting text and chart: {e}")
                # Return original content as text on error
                return {
                    "text_response": {"format": "txt", "data": response_content},
                    "chart_response": None,
                }

        return await asyncio.to_thread(_sync)
