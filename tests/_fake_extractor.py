"""Scripted stand-in for the extraction LLM: emits LightRAG's delimiter format from simple rules
(capitalized phrases become entities; entities in the same sentence are related)."""

from __future__ import annotations

import re

_FENCE = re.compile(r"---Input Text---\s*```\s*(.*?)```", re.S)
_ENTITY = re.compile(r"\b(?:[A-Z][A-Za-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][A-Za-z]+|[A-Z]{2,}))*")
_SKIP = {"The", "A", "An", "All", "Any", "Each", "Every", "If", "In", "On", "For", "Where", "When", "This", "Section",
         "Document", "Table", "It", "They", "Staff", "No", "Before", "After", "Within", "Where"}


class FakeExtractor:
    model = "fake-extractor"

    def __init__(self):
        self.prompts: list[str] = []

    def text(self, system, messages):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        match = _FENCE.search(prompt)
        if not match:  # description-merge summaries and anything else
            return "Combined description."
        lines, seen = [], set()
        for sentence in re.split(r"(?<=[.!?])\s+|\n", match.group(1)):
            names = [m.group(0) for m in _ENTITY.finditer(sentence) if m.group(0) not in _SKIP and len(m.group(0)) > 2]
            names = list(dict.fromkeys(names))
            for name in names:
                if name not in seen:
                    seen.add(name)
                    lines.append(f"entity<|#|>{name}<|#|>concept<|#|>{name} is mentioned: {sentence.strip()[:200]}")
            for a, b in zip(names, names[1:]):
                lines.append(f"relation<|#|>{a}<|#|>{b}<|#|>related<|#|>{a} and {b} appear together: {sentence.strip()[:150]}")
        lines.append("<|COMPLETE|>")
        return "\n".join(lines)
