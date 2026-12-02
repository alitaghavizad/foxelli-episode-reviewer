"""Gemini client (google-genai). NOT exercised against the real API yet: written to the SDK documentation
and covered by tests with a fake SDK object. The visitor's key is passed in and never stored or logged."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from ..config import load_models_cfg
from ..schemas import Candidate, EpisodeInfo, Shot, Usage, Verdict
from .base import EvidencePacket, Part, active_model, add_usage

VERIFY_PROMPT = (
    "You are a strict QA reviewer for AI-generated vertical microdramas. For each numbered item you get a "
    "detector's claim and image evidence. Decide whether it is a REAL, visible problem a content strategist "
    "would ask to fix (face or outfit changing between shots, prop or lighting jump, distorted hands or faces, "
    "garbled text, off lip-sync). Ignore normal camera angle changes and natural expression changes. Answer with "
    "JSON: a list of objects {\"i\": number, \"confirmed\": bool, \"confidence\": 0..1, \"description\": one "
    "sentence, \"severity\": \"critical\"|\"minor\"}. Use critical only for problems obvious to a casual viewer."
)
VIDEO_PROMPT = (
    "Watch this vertical microdrama episode (video and audio). List problems a content strategist would flag: "
    "character_consistency, continuity, visual_defect, audio, story. Reply with JSON: a list of {\"t\": seconds, "
    "\"category\": ..., \"description\": one sentence, \"severity\": \"critical\"|\"minor\"}. Only include problems "
    "you are confident about. If there are none, return []."
)
CATEGORIES = ("character_consistency", "continuity", "visual_defect", "audio", "story",
              "clarity", "pacing", "shot_choice", "performance", "edit_suggestion")


def _json(text: str):
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    return json.loads(m.group(1)) if m else []


class GeminiVisionClient:
    name = "gemini"

    def __init__(self, api_key: str, sdk=None):
        cfg = load_models_cfg()
        self.model = active_model()
        self.verify_model = os.environ.get("EPISODE_MODEL") or cfg["models"]["verify"]
        if sdk is None:
            from google import genai  # imported lazily so tests and the mock path never need it
            from google.genai import types as _types
            # A call that never returns would block the whole review forever, so every call has a time limit.
            sdk = genai.Client(api_key=api_key, http_options=_types.HttpOptions(timeout=240_000))
        self._client = sdk
        self.last_error = ""

    def _call(self, model: str, contents, usage: Usage) -> str:
        try:
            from google.genai import types
            config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1)
        except Exception:                      # SDK absent (tests with a fake client)
            config = None
        resp = self._client.models.generate_content(model=model, contents=contents, config=config)
        um = getattr(resp, "usage_metadata", None)
        add_usage(usage, model, int(getattr(um, "prompt_token_count", 0) or 0),
                  int(getattr(um, "candidates_token_count", 0) or 0))
        return resp.text or ""

    def check_key(self) -> None:
        self._client.models.get(model=self.model)

    def complete(self, parts: list[Part], usage: Usage, temperature: float = 0.4, model: str | None = None) -> str:
        """Generic multimodal call used by the strategist pass. Returns the raw JSON text."""
        from google.genai import types
        contents: list = []
        for kind, data in parts:
            if kind == "text":
                contents.append(data)
            elif kind == "image":
                contents.append(types.Part.from_bytes(data=data, mime_type="image/jpeg"))
            elif kind == "audio":
                contents.append(types.Part.from_bytes(data=data, mime_type="audio/mp3"))
            elif kind == "video":
                fps = load_models_cfg().get("strategist", {}).get("video_fps")
                part = types.Part.from_bytes(data=data, mime_type="video/mp4")
                if fps:
                    try:                       # sample more than 1 frame per second: shots here are 2 to 3 s long
                        part.video_metadata = types.VideoMetadata(fps=float(fps))
                    except Exception:
                        pass
                contents.append(part)
        mdl = model or self.model
        level = load_models_cfg().get("strategist", {}).get("thinking")      # "low": default thinking is slow and costly
        kwargs = dict(response_mime_type="application/json", temperature=temperature)
        try:
            cfg = (types.GenerateContentConfig(**kwargs, thinking_config=types.ThinkingConfig(thinking_level=level))
                   if level else types.GenerateContentConfig(**kwargs))
            resp = self._client.models.generate_content(model=mdl, contents=contents, config=cfg)
        except Exception as e:
            if level and "thinking" in str(e).lower():                       # the model does not accept this level
                resp = self._client.models.generate_content(model=mdl, contents=contents,
                                                            config=types.GenerateContentConfig(**kwargs))
            else:
                raise
        um = getattr(resp, "usage_metadata", None)
        # thought tokens are billed as output
        add_usage(usage, mdl, int(getattr(um, "prompt_token_count", 0) or 0),
                  int(getattr(um, "candidates_token_count", 0) or 0) + int(getattr(um, "thoughts_token_count", 0) or 0))
        return resp.text or ""

    def _part(self, data: bytes):
        from google.genai import types
        return types.Part.from_bytes(data=data, mime_type="image/jpeg")

    def verify(self, packets: list[EvidencePacket], usage: Usage) -> list[Verdict]:
        verdicts: list[Verdict] = []
        for start in range(0, len(packets), 8):  # batch several candidates per request
            batch = packets[start:start + 8]
            contents: list = [VERIFY_PROMPT]
            for i, p in enumerate(batch):
                contents.append(f"Item {i}: category={p.candidate.category}; detector={p.candidate.detector}; "
                                f"claim: {p.candidate.hint}. {p.context}")
                contents.extend(self._part(b) for b in p.images)
            try:
                data = _json(self._call(self.verify_model, contents, usage))
            except Exception:
                data = []
            by_i = {int(d.get("i", -1)): d for d in data if isinstance(d, dict)}
            for i, p in enumerate(batch):
                d = by_i.get(i) or {}
                sev = d.get("severity")
                verdicts.append(Verdict(confirmed=bool(d.get("confirmed")),
                                        confidence=float(d.get("confidence", 0.0)),
                                        description=str(d.get("description", p.candidate.hint)),
                                        severity=sev if sev in ("critical", "minor") else "minor"))
        return verdicts

    def review_video(self, video: Path, info: EpisodeInfo, usage: Usage) -> list[Candidate]:
        # Files API: inline video is limited to about 20 MB, an episode can be much larger.
        uploaded = None
        try:
            uploaded = self._client.files.upload(file=str(video))
            deadline = time.time() + 180
            while getattr(getattr(uploaded, "state", None), "name", "ACTIVE") == "PROCESSING":
                if time.time() > deadline:
                    return []
                time.sleep(2)
                uploaded = self._client.files.get(name=uploaded.name)
            data = _json(self._call(self.model, [uploaded, VIDEO_PROMPT], usage))
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"[:300]
            return []
        finally:
            if uploaded is not None:
                try:
                    self._client.files.delete(name=uploaded.name)
                except Exception:
                    pass
        out = []
        for d in data if isinstance(data, list) else []:
            try:
                cat = d["category"] if d.get("category") in CATEGORIES else "visual_defect"
                out.append(Candidate(t=float(d["t"]), category=cat, detector="gemini_video", score=0.6,
                                     hint=str(d.get("description", "")),
                                     severity_hint=d.get("severity", "minor")))
            except Exception:
                continue
        return out

    def story(self, transcript_hint: str, shots: list[Shot], info: EpisodeInfo, usage: Usage) -> list[Candidate]:
        lens = ", ".join(f"{s.start:.1f}-{s.end:.1f}s" for s in shots[:60])
        prompt = (f"Episode of {info.duration:.0f}s with shots: {lens}. {transcript_hint} Judge the story only: weak "
                  "opening hook in the first 3 seconds, slow stretches, a cliffhanger ending that does not land. "
                  "Reply with JSON list of {\"t\": seconds, \"description\": one sentence, \"severity\": ...}; [] if fine.")
        try:
            data = _json(self._call(self.model, [prompt], usage))
        except Exception:
            return []
        return [Candidate(t=float(d["t"]), category="story", detector="gemini_story", score=0.6,
                          hint=str(d.get("description", "")), severity_hint=d.get("severity", "minor"))
                for d in data if isinstance(d, dict) and "t" in d]
