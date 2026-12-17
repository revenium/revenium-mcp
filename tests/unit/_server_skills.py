"""Read the cost skills the server ships, and the tool calls each one tells Claude to make.

A skill writes each call as a line that names the tool in backticks and ends with a
colon, then a json block of the arguments. An amount the user must give is written
AMOUNT, which leaves the block unreadable as json until a number replaces it. A
sample of a file the skill writes as JSON lines sits in a jsonl block instead, so it
is never read as a call.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = REPO_ROOT / "src" / "revenium_mcp_server"
SKILLS_DIR = PACKAGE_DIR / "skills"
COST_SKILLS = ("find-cost-spikes", "set-spend-alert", "spend-report", "spend-summary")
AMOUNT_PLACEHOLDER = "AMOUNT"

_JSON_BLOCK = re.compile(r"```json\n(.*?)\n```", re.DOTALL)
_JSON_LINES_BLOCK = re.compile(r"```jsonl\n(.*?)\n```", re.DOTALL)
_TOOL_CALL = re.compile(
    r"`(?P<tool>[a-z_]+)`[^`\n]*:\n\n```json\n(?P<arguments>.*?)\n```", re.DOTALL
)


class SkillCall(NamedTuple):
    skill: str
    tool: str
    arguments: dict


def skill_text(skill: str) -> str:
    return (SKILLS_DIR / skill / "SKILL.md").read_text()


def json_blocks(skill: str) -> list[str]:
    return _JSON_BLOCK.findall(skill_text(skill))


def json_lines_examples(skill: str) -> list[dict]:
    return [
        json.loads(line)
        for block in _JSON_LINES_BLOCK.findall(skill_text(skill))
        for line in block.splitlines()
    ]


def skill_calls(skill: str, amount: float = 25) -> list[SkillCall]:
    return [
        SkillCall(
            skill,
            match["tool"],
            json.loads(match["arguments"].replace(AMOUNT_PLACEHOLDER, str(amount))),
        )
        for match in _TOOL_CALL.finditer(skill_text(skill))
    ]


def skill_call(skill: str, action: str, amount: float = 25) -> SkillCall:
    (call,) = [c for c in skill_calls(skill, amount) if c.arguments["action"] == action]
    return call
