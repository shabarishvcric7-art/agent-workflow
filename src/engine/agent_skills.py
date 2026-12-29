# Source: agentbuilder-be src/engine/agent_skills.py -- the runtime half only.
# skills_prompt_section, skill_tool_names, make_load_skill_tool and the two
# constants are copied unchanged (test_standalone_skills compares them); the
# database resolvers stay on the platform, which bakes the resolved skills
# into the export (templateExportHandler._export_skills).
"""Attachable agent skills with progressive disclosure.

Agents see only a cheap index (name + description) in their prompt; the full
instructions are returned by the ``load_skill`` tool when the agent decides a
skill matches the task. In a deployed app the skills come from the export:
``agent_config["skills"]``, each ``{name, description, instructions,
tool_names}``.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool

LOAD_SKILL_TOOL_NAME = "load_skill"

_LOAD_SKILL_DESCRIPTION = (
    "Load the full step-by-step instructions for one of your attached skills. "
    "Call this BEFORE acting whenever a skill in your AVAILABLE SKILLS index "
    "matches the current task. Argument: the exact skill name from the index."
)


def exported_skills(agent_config: dict[str, Any]) -> list[dict[str, Any]]:
    """The agent's exported skills, each with a name and instructions; an
    export from before skills were exported has none."""
    skills = []
    seen: set[str] = set()
    for skill in agent_config.get("skills") or []:
        if not isinstance(skill, dict):
            continue
        name = str(skill.get("name") or "").strip()
        instructions = str(skill.get("instructions") or "").strip()
        if not name or not instructions or name in seen:
            continue
        seen.add(name)
        skills.append(
            {
                "name": name,
                "description": str(skill.get("description") or ""),
                "instructions": instructions,
                "tool_names": [
                    n for n in skill.get("tool_names") or [] if isinstance(n, str) and n
                ],
            }
        )
    return skills


def skills_prompt_section(skills: list[dict[str, Any]]) -> str:
    """Render the AVAILABLE SKILLS index for the system prompt."""
    if not skills:
        return ""
    lines = [
        "---",
        "## AVAILABLE SKILLS",
        "You have the following skills. When one matches the task, call "
        f"`{LOAD_SKILL_TOOL_NAME}` with its exact name and follow the returned "
        "instructions. Do not guess a skill's procedure from its name.",
        "",
    ]
    lines.extend(f"- **{s['name']}** — {s['description']}" for s in skills)
    return "\n".join(lines)


def skill_tool_names(skills: list[dict[str, Any]]) -> list[str]:
    """Deduplicated MCP tool names declared by the attached skills."""
    seen: set[str] = set()
    names: list[str] = []
    for skill in skills:
        for name in skill.get("tool_names") or []:
            if isinstance(name, str) and name and name not in seen:
                seen.add(name)
                names.append(name)
    return names


def make_load_skill_tool(skills: list[dict[str, Any]]) -> StructuredTool:
    """Build the load_skill tool over the agent's attached skills.

    The tool's metadata maps each Skills Marketplace skill's name to its
    skill_id and published skill_versions id (``skill_refs``); the metrics
    callback copies the pair of the skill a call names onto the load_skill
    span's attributes (ITMLEDSI-8810), since names are not unique.
    """
    catalog = {s["name"]: s for s in skills}
    skill_refs = {
        name: {key: skill[key] for key in ("skill_id", "skill_version_id", "manifest_hash", "governance_tier")
               if skill.get(key) is not None}
        for name, skill in catalog.items()
        if skill.get("skill_id") is not None
    }

    def load_skill(name: str) -> str:
        skill = catalog.get(name.strip())
        if skill is None:
            available = ", ".join(sorted(catalog)) or "none"
            return f"Unknown skill '{name}'. Available skills: {available}."
        header = f"# Skill: {skill['name']}\n\n"
        tools = skill.get("tool_names") or []
        tools_note = (
            f"\n\nTools used by this skill: {', '.join(tools)}" if tools else ""
        )
        return header + skill["instructions"] + tools_note

    return StructuredTool.from_function(
        func=load_skill,
        name=LOAD_SKILL_TOOL_NAME,
        description=_LOAD_SKILL_DESCRIPTION,
        metadata={"skill_refs": skill_refs} if skill_refs else None,
    )
