"""Semantic matching of a predicted note to a strategist note. Two notes can describe the same moment in very
different words, so the evaluation asks a judge. Judges are batch callables: list of (Issue, Gold) -> list of bool."""
from __future__ import annotations

import json
import re

from .config import load_models_cfg
from .schemas import Issue, Usage
from .strategist.notes import similarity


def token_judge(pairs: list[tuple[Issue, "object"]]) -> list[bool]:
    """Offline stand-in: a word-overlap test. Crude; use the Gemini judge for real numbers."""
    return [similarity(p.description, g.description) >= 0.12 for p, g in pairs]


PROMPT = (
    "You compare two review notes written about the same short video. Note A was written by a human content "
    "strategist, note B by an automatic tool. For each numbered pair decide whether B points out essentially the same "
    "issue as A (same problem about the same thing, even if worded differently or suggesting a different fix). "
    "A vague note that only shares a topic does not count. Reply with JSON only: a list of "
    "{\"i\": number, \"same\": true|false}.\n\n"
)


LOOSE_PROMPT = (
    "You compare two review notes about the same short video. Note A was written by a human content strategist, "
    "note B by an automatic tool. For each numbered pair decide whether a lenient editor would say B covers A: B "
    "points at the same moment AND the same kind of problem or the same shot or subject, even if the wording, the "
    "exact cause or the suggested fix differ. Reply with JSON only: a list of "
    "{\"i\": number, \"same\": true|false}.\n\n"
)


class GeminiJudge:
    """strict (default): essentially the same issue. loose: same moment and same kind of problem."""

    def __init__(self, client, usage: Usage | None = None, batch: int = 40, loose: bool = False):
        self.client, self.usage, self.batch, self.loose = client, usage or Usage(), batch, loose

    def __call__(self, pairs: list[tuple[Issue, "object"]]) -> list[bool]:
        out: list[bool] = []
        for s in range(0, len(pairs), self.batch):
            chunk = pairs[s:s + self.batch]
            body = "\n".join(f"{i}. A: {g.description.strip()[:300]!r} | B: {p.description.strip()[:300]!r}"
                             for i, (p, g) in enumerate(chunk))
            try:
                text = self.client.complete([("text", (LOOSE_PROMPT if self.loose else PROMPT) + body)], self.usage, 0.0,
                                            model=load_models_cfg()["models"].get("judge"))
                m = re.search(r"\[.*\]", text, re.S)
                answers = {int(d["i"]): bool(d.get("same")) for d in (json.loads(m.group(0)) if m else [])}
            except Exception:
                answers = {}
            out.extend(answers.get(i, False) for i in range(len(chunk)))
        return out
