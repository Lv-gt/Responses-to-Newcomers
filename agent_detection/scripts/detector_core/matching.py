from __future__ import annotations

import re


# Normalize Markdown only for matching.
MARKDOWN_LINK = re.compile(r"\[([^\]\r\n]+)\]\(([^\)\r\n]+)\)")
TARGET_EMPHASIS = re.compile(
    r"(?<!\w)(?P<marker>\*{1,3}|_{1,3})(?P<text>.+?)(?P=marker)"
    r"(?!\w)"
)
INLINE_CODE = re.compile(r"`+[^`\r\n]*`+")


def normalize_text(line: str) -> str:
    return MARKDOWN_LINK.sub(r"\1 (\2)", line)


def normalize_target(target: str) -> str:
    """Normalize emphasis and mask complete Markdown inline-code spans."""
    target = TARGET_EMPHASIS.sub(r"\g<text>", target or "")
    return INLINE_CODE.sub(" ", target)


class EvidenceScanner:
    """Collect the distinct tools matched across all channels of one PR."""

    def __init__(self, registry):
        self.registry = registry
        self.tools = set()

    def identity(self, login, name="", email=""):
        identity = self.registry.render_identity(login=login, name=name, email=email)
        self.tools.update(match[0] for match in self.registry.author_matches(identity))

    def text(self, value, *, commit=False):
        if not value:
            return
        for raw_line in value.splitlines():
            line = normalize_text(raw_line)
            for target, _, _ in self.registry.attribution_targets(line):
                matches = self.registry.text_matches(normalize_target(target))
                self.tools.update(match[0] for match in matches)
        if commit:
            self.tools.update(match[0] for match in self.registry.raw_message_matches(value))

    def branch(self, value):
        for pattern, tool, _ in self.registry.branch_patterns:
            if pattern.search(value):
                self.tools.add(tool)
