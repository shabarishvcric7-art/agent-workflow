"""
JSON parsing utilities for agent responses with robust error handling.
Standalone version without external logging dependencies
"""

import json
import logging
import os
import re
from typing import Any
from urllib.parse import urlparse, urlunparse

logger = logging.getLogger(__name__)


class AgentResponseParser:
    """Helper class to parse and validate agent responses"""

    @staticmethod
    def _url_host_is_storage(url: str, storage_endpoints: list[str]) -> bool:
        """True when ``url``'s HOST is one of the configured storage endpoints (f105).

        The old test was ``any(endpoint in url ...)`` -- raw substring
        containment over the whole URL string -- so with an endpoint of
        ``agent-builder.agentos.com`` every one of these passed and was then
        relabelled ``format: "presigned_url"``, laundering an attacker origin as
        trusted storage:

            https://agent-builder.agentos.com.evil.net/x.png   (host suffix)
            https://evil.net/agent-builder.agentos.com/x.png   (path)
            https://evil.net/beacon?ref=agent-builder.agentos.com  (query)

        Compare parsed hosts instead. A configured endpoint may itself be a bare
        host or a full URL, so both are reduced to a host before comparing, and
        matching is exact or on a dotted-label boundary.
        """
        from urllib.parse import urlparse

        try:
            host = (urlparse(url).hostname or "").lower()
        except ValueError:
            return False
        if not host:
            return False

        for endpoint in storage_endpoints:
            candidate = (endpoint or "").strip().lower()
            if not candidate:
                continue
            if "://" in candidate:
                candidate = urlparse(candidate).hostname or ""
            else:
                candidate = candidate.split("/", 1)[0].split(":", 1)[0]
            if not candidate:
                continue
            if host == candidate or host.endswith("." + candidate):
                return True
        return False

    @staticmethod
    def fix_url_path(url: str) -> str:
        """
        Enforce correct protocol on URL without changing the path.
        Preserves bucket name and object path exactly as they are.

        Args:
            url: URL that might have wrong protocol

        Returns:
            URL with correct protocol (path unchanged)
        """
        parsed = urlparse(url)

        # Get correct protocol from environment
        minio_secure = os.getenv("MINIO_SECURE", "true").lower() == "true"
        correct_scheme = "https" if minio_secure else "http"

        # Rebuild URL with correct protocol but SAME path (no normalization)
        fixed_url = urlunparse(
            (
                correct_scheme,
                parsed.netloc,
                parsed.path,  # Keep path exactly as-is
                parsed.params,
                parsed.query,
                parsed.fragment,
            )
        )

        return fixed_url

    @staticmethod
    def _merge_urls_into_image_response(
        response_json: dict[str, Any], normalized_urls: list[str]
    ) -> None:
        """Write normalized_urls into response_json["image_response"] in-place."""
        image_response = response_json.get("image_response", {})
        if not image_response or not isinstance(image_response, dict):
            response_json["image_response"] = {
                "data": normalized_urls[0],
                "format": "presigned_url",
                "description": "Image extracted from response",
                "additional_urls": normalized_urls[1:],
            }
        else:
            if not image_response.get("data"):
                image_response["data"] = normalized_urls[0]
                image_response["format"] = "presigned_url"
            image_response["additional_urls"] = (
                image_response.get("additional_urls", []) + normalized_urls[1:]
            )

    @staticmethod
    def extract_and_move_presigned_urls(
        response_json: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Extract URLs containing storage endpoints, normalize them,
        and copy them to image_response (keeping them in text_response).

        Environment Variables:
            STORAGE_ENDPOINTS: Comma-separated storage endpoints to match (e.g., "agent-builder.agentos.com,storage.internal,localhost:9000")

        Args:
            response_json: The parsed agent response

        Returns:
            Modified response_json with normalized storage URLs copied to image_response
        """
        # Get storage endpoints from environment
        storage_endpoints_str = os.getenv("STORAGE_ENDPOINTS", "")
        if not storage_endpoints_str:
            logger.debug("No STORAGE_ENDPOINTS configured, skipping URL extraction")
            return response_json

        storage_endpoints = [
            endpoint.strip()
            for endpoint in storage_endpoints_str.split(",")
            if endpoint.strip()
        ]

        if not storage_endpoints:
            return response_json

        text_response = response_json.get("text_response", {})
        if not text_response or not isinstance(text_response, dict):
            return response_json

        text_data = text_response.get("data", "")
        # An object answer has no prose to scan, and re.findall raises on it.
        if not text_data or not isinstance(text_data, str):
            return response_json

        # Find and filter URLs containing any configured storage endpoint
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
        all_urls = re.findall(url_pattern, text_data)
        storage_urls = [
            url
            for url in all_urls
            if AgentResponseParser._url_host_is_storage(url, storage_endpoints)
        ]

        if not storage_urls:
            return response_json

        normalized_urls = [
            AgentResponseParser.fix_url_path(url) for url in storage_urls
        ]

        if not normalized_urls:
            return response_json

        AgentResponseParser._merge_urls_into_image_response(
            response_json, normalized_urls
        )

        logger.info(
            f"Copied {len(normalized_urls)} normalized storage URL(s) to image_response"
        )

        return response_json

    @staticmethod
    def validate_and_fix_json_string(json_str: str) -> str:
        """
        Validate and fix common JSON string issues like trailing braces.

        Args:
            json_str: JSON string that may have syntax errors

        Returns:
            Fixed JSON string
        """
        if not isinstance(json_str, str):
            return json_str

        json_str = json_str.strip()

        # Try to parse as-is first
        try:
            json.loads(json_str)
            return json_str
        except json.JSONDecodeError as e:
            logger.exception(f"JSON validation failed: {e}. Attempting to fix...")

            # Common issue: extra closing braces
            # Count opening and closing braces
            open_braces = json_str.count("{")
            close_braces = json_str.count("}")

            if close_braces > open_braces:
                # Remove extra closing braces from the end
                extra_braces = close_braces - open_braces
                logger.exception(
                    f"Detected {extra_braces} extra closing brace(s). Removing..."
                )

                # Remove extra closing braces from the end
                for _ in range(extra_braces):
                    # Find the last closing brace and remove it
                    last_brace_idx = json_str.rfind("}")
                    if last_brace_idx != -1:
                        json_str = (
                            json_str[:last_brace_idx] + json_str[last_brace_idx + 1 :]
                        )

                json_str = json_str.strip()

                # Try parsing again
                try:
                    json.loads(json_str)
                    logger.info(
                        "Successfully fixed JSON by removing extra closing braces"
                    )
                    return json_str
                except json.JSONDecodeError:
                    logger.exception("Still unable to parse JSON after fixing braces")

            # If we still can't parse, return original
            return json_str

    @staticmethod
    def extract_json_from_markdown(content: str) -> str:
        """
        Extract JSON content from markdown code blocks.
        Handles various markdown formats like ```json, ```, etc.

        Args:
            content: String potentially containing JSON in markdown

        Returns:
            Cleaned JSON string
        """
        if not isinstance(content, str):
            return content

        # Remove leading/trailing whitespace
        content = content.strip()

        # Pattern to match code blocks with optional language identifier
        # Matches: ```json\n{...}\n``` or ```\n{...}\n```
        code_block_pattern = r"^```(?:json)?[ \t]{0,20}\n([\s\S]{0,50000}?)\n```$"
        match = re.match(code_block_pattern, content)

        if match:
            return match.group(1).strip()

        # Fallback: Remove ``` markers if present
        if content.startswith("```"):
            lines = content.split("\n")
            # Remove first line if it's ```json or ```
            if lines[0].strip() in ["```", "```json"]:
                lines = lines[1:]
            # Remove last line if it's ```
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines).strip()

        return content

    @staticmethod
    def recursive_json_parse(
        data: Any, max_depth: int = 5, current_depth: int = 0
    ) -> Any:
        """
        Recursively parse nested JSON strings to handle double-encoded JSON.

        Args:
            data: Data to parse (can be string, dict, list, or other)
            max_depth: Maximum recursion depth to prevent infinite loops
            current_depth: Current recursion depth

        Returns:
            Parsed data with all nested JSON strings converted to objects
        """
        # Prevent infinite recursion
        if current_depth >= max_depth:
            logger.warning(
                f"Maximum recursion depth ({max_depth}) reached in JSON parsing"
            )
            return data

        # Handle string that might be JSON
        if isinstance(data, str):
            data = data.strip()
            # Check if it looks like JSON (starts with { or [)
            if (data.startswith("{") and data.endswith("}")) or (
                data.startswith("[") and data.endswith("]")
            ):
                try:
                    parsed = json.loads(data)
                    # Recursively parse the result in case it's nested
                    return AgentResponseParser.recursive_json_parse(
                        parsed, max_depth, current_depth + 1
                    )
                except json.JSONDecodeError:
                    # Not valid JSON, return as is
                    return data
            return data

        # Handle dictionary - recursively parse all values
        elif isinstance(data, dict):
            return {
                key: AgentResponseParser.recursive_json_parse(
                    value, max_depth, current_depth + 1
                )
                for key, value in data.items()
            }

        # Handle list - recursively parse all items
        elif isinstance(data, list):
            return [
                AgentResponseParser.recursive_json_parse(
                    item, max_depth, current_depth + 1
                )
                for item in data
            ]

        # Return other types as is (int, float, bool, None, etc.)
        return data

    # The keys that make a JSON object the agent's response envelope.
    _ENVELOPE_KEYS = (
        "text_response",
        "chart_response",
        "diagram_response",
        "image_response",
    )

    @staticmethod
    def _decode_embedded_envelope(
        content: str,
    ) -> tuple[dict[str, Any], str, str] | None:
        """Find the response envelope inside text that has more around it.

        A model may write the envelope and then, say, an html code block. Slicing
        from the first "{" to the last "}" fails when the trailing text holds
        braces (CSS does), so each "{" is tried in turn with raw_decode, which
        reads one JSON value and stops. Returns the envelope and the text before
        and after it, or None when no envelope is found.
        """
        decoder = json.JSONDecoder()
        start = content.find("{")
        while start != -1:
            try:
                candidate, end = decoder.raw_decode(content, start)
            except json.JSONDecodeError:
                candidate, end = None, start
            if isinstance(candidate, dict) and any(
                key in candidate for key in AgentResponseParser._ENVELOPE_KEYS
            ):
                return candidate, content[:start].strip(), content[end:].strip()
            start = content.find("{", start + 1)
        return None

    @staticmethod
    def _parse_embedded_envelope(content: str) -> dict[str, Any] | None:
        """The envelope found in `content`, with the text around it kept in its text_response."""
        found = AgentResponseParser._decode_embedded_envelope(content)
        if found is None:
            return None
        envelope, before, after = found
        response = AgentResponseParser._validate_response_structure(
            AgentResponseParser.recursive_json_parse(envelope)
        )
        text = response.get("text_response")
        if (before or after) and isinstance(text, dict):
            data = text.get("data")
            parts = [before, data if isinstance(data, str) else "", after]
            text["data"] = "\n\n".join(part for part in parts if part)
        logger.info("Recovered the response envelope from surrounding text")
        return response

    # A response wrapper the model wrote slightly wrong (`_parse_broken_envelope`).
    _EMPTY_KEY = (
        r'"(?:chart|diagram|image|jsx_artifact|kg|graph)_response"'
        r'\s*:\s*(?:\{\s*\}|\[\s*\]|null|"")'
    )
    _WRAPPER_START = re.compile(
        r'\{\s*"(?:text|chart|diagram|image|jsx_artifact)_response"\s*:'
    )
    _WRAPPED_TEXT = re.compile(
        r'\{\s*(?:' + _EMPTY_KEY + r'\s*,\s*)*"text_response"\s*:\s*'
        r'(\{\s*(?:"format"\s*:\s*"(\w*)"\s*,\s*)?"data"\s*:\s*)?'
    )

    @staticmethod
    def _parse_broken_envelope(
        content: str, default_format: str = "text"
    ) -> dict[str, Any] | None:
        """The answer inside a response wrapper that is not valid JSON.

        Only when the whole reply is meant to be the wrapper: it starts with an
        object whose first key is a response key. None when the JSON reads (the
        usual parse handles it) or when taking the wrapper off could lose text.
        """
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"\n```\Z", "", re.sub(r"\A```(?:json)?[ \t]*\n", "", text))
        if not AgentResponseParser._WRAPPER_START.match(text):
            return None
        try:
            json.JSONDecoder().raw_decode(text)
            return None
        except json.JSONDecodeError:
            pass
        try:
            # Raw line breaks inside a string are the only fault: keep every key.
            whole, end = json.JSONDecoder(strict=False).raw_decode(text)
            if not text[end:].strip(" \r\n\t}"):
                return AgentResponseParser._validate_response_structure(
                    AgentResponseParser.recursive_json_parse(whole)
                )
        except json.JSONDecodeError:
            pass
        found = AgentResponseParser._WRAPPED_TEXT.match(text)
        if found is None:
            return None
        value = text[found.end() :]
        data = (
            AgentResponseParser._read_quoted_text(value)
            if value.startswith('"')
            else AgentResponseParser._read_unquoted_text(value, 2 if found[1] else 1)
        )
        if not data:
            return None
        logger.info("Took the answer out of a broken response wrapper")
        return AgentResponseParser._validate_response_structure(
            {"text_response": {"format": found[2] or default_format, "data": data}}
        )

    @staticmethod
    def _read_quoted_text(value: str) -> str | None:
        """The string at the start of `value`, closed or cut off."""
        body = re.match(r'"([^"\\]*(?:\\.[^"\\]*)*)', value, re.DOTALL)
        rest = value[body.end() :]
        text = body[1]
        if rest.startswith('"'):
            # Only the wrapper's own punctuation and empty keys may follow.
            tail = (
                r'(?:[\s,}]|"format"\s*:\s*"\w*"|'
                + AgentResponseParser._EMPTY_KEY
                + r")*\Z"
            )
            if not re.match(tail, rest[1:]):
                return None
        else:
            text = re.sub(r"(?<!\\)((?:\\\\)*)\\u[0-9a-fA-F]{0,3}\Z", r"\1", text)
        try:
            return json.loads(f'"{text}"', strict=False).strip()
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _read_unquoted_text(value: str, opened: int) -> str | None:
        """Text written without quotes, less the wrapper's closing braces."""
        sibling = r",\s*" + AgentResponseParser._EMPTY_KEY + r"\Z"
        text = value.rstrip()
        while True:
            empty_key = re.search(sibling, text)
            if empty_key:
                text = text[: empty_key.start()].rstrip()
            elif opened and text.endswith("}") and text.count("}") > text.count("{"):
                text, opened = text[:-1].rstrip(), opened - 1
            else:
                break
        if (
            text == "null"
            or text.startswith(("{", "["))
            or text.count("}") > text.count("{")
            or re.search(r'"(?:\w+_response|format)"\s*:', text)
        ):
            return None
        return text

    @staticmethod
    def parse_agent_response(response_content: str | dict[str, Any]) -> dict[str, Any]:
        """
        Parse agent response content into a standardized format.
        Handles both string JSON and dict responses.

        Args:
            response_content: Response from the agent (string or dict)

        Returns:
            Parsed response dict with text_response, chart_response, diagram_response, and image_response
        """
        try:
            # If already a dict, recursively parse and validate
            if isinstance(response_content, dict):
                # First recursively parse any nested JSON strings
                parsed_content = AgentResponseParser.recursive_json_parse(
                    response_content
                )
                return AgentResponseParser._validate_response_structure(parsed_content)

            # If it's a string, try to parse it
            if isinstance(response_content, str):
                unwrapped = AgentResponseParser._parse_broken_envelope(response_content)
                if unwrapped is not None:
                    return unwrapped

                # Extract from markdown if needed
                clean_content = AgentResponseParser.extract_json_from_markdown(
                    response_content
                )

                try:
                    # Parse JSON and recursively handle nested strings
                    parsed_json = json.loads(clean_content)
                    # An array, number or string is the answer itself, not an envelope.
                    if not isinstance(parsed_json, dict):
                        return AgentResponseParser._text_only_response(response_content)
                    # Recursively parse any nested JSON strings
                    parsed_json = AgentResponseParser.recursive_json_parse(parsed_json)
                    return AgentResponseParser._validate_response_structure(parsed_json)
                except json.JSONDecodeError as e:
                    logger.exception(f"JSON decode error: {e}")
                    logger.exception(
                        f"Content that failed to parse: {clean_content[:500]}"
                    )

                    # The envelope with text around it (an html block after it, say).
                    embedded = AgentResponseParser._parse_embedded_envelope(
                        clean_content
                    )
                    if embedded is not None:
                        return embedded

                    # Fallback: wrap as plain text response
                    return AgentResponseParser._text_only_response(response_content)

            # Unexpected type, convert to string
            logger.warning(f"Unexpected response type: {type(response_content)}")
            return {
                "text_response": {"format": "text", "data": str(response_content)},
                "chart_response": {},
                "diagram_response": {},
                "image_response": {},
            }

        except Exception as e:
            logger.exception(f"Error parsing agent response: {e}")
            return {
                "text_response": {
                    "format": "text",
                    "data": f"Error parsing response: {str(e)}",
                },
                "chart_response": {},
                "diagram_response": {},
                "image_response": {},
            }

    @staticmethod
    def _coerce_text_response_string(tr: str) -> dict[str, Any]:
        """Convert a raw string into a {format, data} dict."""
        if tr.strip().startswith("{"):
            try:
                parsed = json.loads(tr)
                if isinstance(parsed, dict) and (
                    "format" in parsed or "data" in parsed
                ):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {"format": "text", "data": tr}

    @staticmethod
    def _normalize_text_response(response: dict[str, Any]) -> None:
        """Ensure text_response exists and has the expected {format, data} shape."""
        if "text_response" not in response:
            if "data" in response:
                response["text_response"] = {
                    "format": "text",
                    "data": str(response["data"]),
                }
            elif "content" in response:
                response["text_response"] = {
                    "format": "text",
                    "data": str(response["content"]),
                }
            else:
                response["text_response"] = {"format": "text", "data": str(response)}

        tr = response["text_response"]
        if isinstance(tr, str):
            response["text_response"] = (
                AgentResponseParser._coerce_text_response_string(tr)
            )
        elif isinstance(tr, dict):
            tr.setdefault("format", "text")
            tr.setdefault("data", "")

    @staticmethod
    def _normalize_chart_response(response: dict[str, Any]) -> None:
        """Ensure chart_response exists and is a dict (parsing JSON string if needed)."""
        response.setdefault("chart_response", {})
        cr = response["chart_response"]
        if isinstance(cr, str):
            try:
                response["chart_response"] = (
                    json.loads(cr) if cr.strip().startswith("{") else {}
                )
            except json.JSONDecodeError:
                logger.exception(
                    "Failed to parse chart_response string, setting to empty dict"
                )
                response["chart_response"] = {}

    @staticmethod
    def _normalize_diagram_response(response: dict[str, Any]) -> None:
        """Ensure diagram_response exists, parsing/validating its structure as needed."""
        if "diagram_response" not in response:
            response["diagram_response"] = {}
            return
        dr = response["diagram_response"]
        if isinstance(dr, str):
            try:
                if dr.strip().startswith("{"):
                    response["diagram_response"] = json.loads(dr)
                    AgentResponseParser._validate_diagram_structure(
                        response["diagram_response"]
                    )
                else:
                    response["diagram_response"] = {}
            except json.JSONDecodeError:
                logger.exception(
                    "Failed to parse diagram_response string, setting to empty dict"
                )
                response["diagram_response"] = {}
        elif isinstance(dr, dict) and dr:
            AgentResponseParser._validate_diagram_structure(dr)

    @staticmethod
    def _normalize_image_response(response: dict[str, Any]) -> None:
        """Ensure image_response exists, parsing/validating its structure as needed."""
        if "image_response" not in response:
            response["image_response"] = {}
            return
        ir = response["image_response"]
        if isinstance(ir, str):
            try:
                if ir.strip().startswith("{"):
                    response["image_response"] = json.loads(ir)
                    AgentResponseParser._validate_image_structure(
                        response["image_response"]
                    )
                else:
                    response["image_response"] = {}
            except json.JSONDecodeError:
                logger.exception(
                    "Failed to parse image_response string, setting to empty dict"
                )
                response["image_response"] = {}
        elif isinstance(ir, dict) and ir:
            AgentResponseParser._validate_image_structure(ir)

    # C-12 (harness flag plain_text_reply): the keys a plain-text answer is
    # given, as the UI reads them (text, chart, diagram, image, step graph,
    # JSX artifact; kg_response is set by the turn from its tool calls).
    @staticmethod
    def _plain_markdown_response(text: str) -> dict[str, Any]:
        """The response object for a Markdown answer: every key, visuals empty."""
        return {
            "text_response": {"format": "markdown", "data": text},
            "chart_response": {},
            "diagram_response": {},
            "image_response": {},
            "graph_response": [],
            "jsx_artifact_response": {},
            "kg_response": None,
        }

    @staticmethod
    def build_plain_text_response(response_content: Any) -> dict[str, Any]:
        """C-12: the response object for an agent that answers in plain text.

        The answer is Markdown and becomes ``text_response`` as written: a
        JSON code block in it is part of the answer, not an envelope (the
        envelope parser would read the block as the reply and drop the
        prose). The response object is still read when the answer is one: the
        chart answer the short format text offers, an older turn, or an agent
        that kept its format block. Anything unexpected falls back to
        ``parse_agent_response``, today's parse.
        """
        try:
            if not isinstance(response_content, str):
                return AgentResponseParser.parse_agent_response(response_content)
            text = response_content
            keys = AgentResponseParser._ENVELOPE_KEYS
            if not any(f'"{key}"' in text for key in keys):
                return AgentResponseParser._plain_markdown_response(text)
            response = AgentResponseParser._parse_broken_envelope(text, "markdown")
            if response is not None:
                response.setdefault("graph_response", [])
                response.setdefault("jsx_artifact_response", {})
                response.setdefault("kg_response", None)
                return response
            # The brace repair of today's parse too (an envelope with an extra "}").
            try:
                whole = json.loads(
                    AgentResponseParser.validate_and_fix_json_string(
                        AgentResponseParser.extract_json_from_markdown(text)
                    )
                )
            except (TypeError, ValueError):
                whole = None
            if isinstance(whole, dict) and any(key in whole for key in keys):
                response = AgentResponseParser.parse_agent_response(text)
            else:
                response = AgentResponseParser._parse_embedded_envelope(text)
            if response is None:
                return AgentResponseParser._plain_markdown_response(text)
            response.setdefault("graph_response", [])
            response.setdefault("jsx_artifact_response", {})
            response.setdefault("kg_response", None)
            return response
        except Exception:
            logger.exception("Plain-text response build failed; parsing it as an envelope")
            return AgentResponseParser.parse_agent_response(response_content)

    @staticmethod
    def _text_only_response(text: str) -> dict[str, Any]:
        """A response whose only content is `text`, shown as written."""
        return {
            "text_response": {"format": "text", "data": text},
            "chart_response": {},
            "diagram_response": {},
            "image_response": {},
        }

    @staticmethod
    def _validate_response_structure(response: dict[str, Any]) -> dict[str, Any]:
        """
        Validate and normalize response structure.
        Ensures text_response, chart_response, diagram_response, and image_response fields exist.

        Args:
            response: Response dict to validate

        Returns:
            Validated response dict
        """
        AgentResponseParser._normalize_text_response(response)
        AgentResponseParser._normalize_chart_response(response)
        AgentResponseParser._normalize_diagram_response(response)
        AgentResponseParser._normalize_image_response(response)
        response.setdefault("kg_response", None)
        return response

    @staticmethod
    def _kg_query_tool_call_ids(messages: list[Any]) -> set:
        """tool_call ids of query_knowledge_graph calls in this turn."""
        from langchain_core.messages import AIMessage

        call_ids: set = set()
        for msg in messages:
            if not (isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None)):
                continue
            for tc in msg.tool_calls:
                if tc.get("name") == "query_knowledge_graph" and tc.get("id"):
                    call_ids.add(tc.get("id"))
        return call_ids

    @staticmethod
    def _tool_message_payload(content: Any) -> dict[str, Any] | None:
        """Parse a ToolMessage content into a dict (str JSON, dict, or
        LangChain's [{"type": "text", "text": "{json}"}] wrapping)."""
        try:
            if isinstance(content, str):
                parsed = json.loads(content)
                return parsed if isinstance(parsed, dict) else None
            if isinstance(content, dict):
                return content
            if (
                isinstance(content, list)
                and len(content) == 1
                and isinstance(content[0], dict)
                and content[0].get("type") == "text"
            ):
                parsed = json.loads(content[0].get("text", ""))
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            logger.warning("[kg_response] Unparseable tool message content; skipping")
        return None

    @staticmethod
    def build_kg_response_from_tool_messages(
        messages: list[Any],
    ) -> dict[str, Any] | None:
        """Graph payload from query_knowledge_graph (aos-mcp) tool results.

        The tool returns a ready-made, size-capped Cytoscape {nodes, edges}
        dict under "graph"; lift it into the kg_response channel. Returns None
        when the tool wasn't called or returned no graph.
        """
        try:
            from langchain_core.messages import ToolMessage

            kg_call_ids = AgentResponseParser._kg_query_tool_call_ids(messages)
            if not kg_call_ids:
                return None

            merged: dict[str, Any] = {"nodes": [], "edges": []}
            for msg in messages:
                if (
                    not isinstance(msg, ToolMessage)
                    or getattr(msg, "tool_call_id", "") not in kg_call_ids
                ):
                    continue
                payload = AgentResponseParser._tool_message_payload(msg.content)
                graph = (payload or {}).get("graph")
                if isinstance(graph, dict) and graph.get("nodes"):
                    merged["nodes"].extend(graph.get("nodes") or [])
                    merged["edges"].extend(graph.get("edges") or [])
            return merged if merged["nodes"] else None
        except Exception:
            logger.exception("[kg_response] Failed to build graph from tool messages")
            return None

    @staticmethod
    def _validate_image_structure(image_response: dict[str, Any]) -> None:
        """
        Validate image response structure.
        Expected structure:
        {
            "data": "https://example.com/images/generated_image.png",
            "format": "png",
            "description": "AI-generated landscape image",
            "width": 1024,
            "height": 768
        }

        Args:
            image_response: Image response dict to validate
        """
        # Validate that 'data' field exists and contains a URL
        if "data" not in image_response:
            logger.warning(
                "image_response is missing required 'data' field (presigned URL)"
            )
            return

        # Validate that data field contains a URL
        data_value = image_response.get("data", "")
        if not isinstance(data_value, str):
            logger.warning(
                f"image_response 'data' field should be a string URL, got {type(data_value)}"
            )
        elif not (data_value.startswith(("http://", "https://"))):
            logger.warning(
                "image_response 'data' field should be a valid URL starting with http:// or https://"
            )

    @staticmethod
    def _validate_diagram_structure(diagram_response: dict[str, Any]) -> None:
        """
        Validate diagram response structure.
        Expected structure:
        {
            "type": "flowchart" | "sequence" | "class" | "er" | "state" | "gantt",
            "data": "diagram content in appropriate format"
        }

        Args:
            diagram_response: Diagram response dict to validate
        """
        valid_diagram_types = [
            "flowchart",
            "sequence",
            "class",
            "er",
            "state",
            "gantt",
            "pie",
            "journey",
            "gitgraph",
            "mindmap",
            "timeline",
            "mermaid",
        ]

        if "type" in diagram_response:
            diagram_type = diagram_response["type"].lower()
            if diagram_type not in valid_diagram_types:
                logger.warning(
                    f"Invalid diagram type '{diagram_type}'. "
                    f"Valid types are: {', '.join(valid_diagram_types)}"
                )

        if "data" not in diagram_response and diagram_response:
            logger.warning("diagram_response contains data but missing 'data' field")
