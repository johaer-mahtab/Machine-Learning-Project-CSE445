"""Configurable LLM topic labeler with strict grounding, caching, and trigger guards.

Supported providers (configured via ``src.config.LLMConfig`` + env vars):
- ``openai_compatible``: OpenAI or any OpenAI-compatible chat completions endpoint.
- ``gemini``: Google Gemini REST API (``generativelanguage.googleapis.com``).
- ``ollama``: Local Ollama chat API (``http://localhost:11434/api/chat``).
- ``fallback``: Deterministic, grounded semantic synthesizer (also used automatically
  if no API key env var is set or if an external provider fails transiently).

Cost-control & quality guarantees:
- NEVER invoked on every incoming post.
- Invoked ONLY when:
  (1) a new meaningful topic is established, OR
  (2) an existing topic's composition changes substantially (centroid drift,
      keyword turnover, or split/merge event beyond configurable thresholds).
- Retains cached labels when the topic remains semantically consistent.
- Never hardcodes API keys; reads credentials strictly from config/environment.
- Rejects vague/generic names (e.g. "General News", "Technology", "Miscellaneous").
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import httpx
import numpy as np

from src.config import LLMConfig
from src.embeddings.sbert import l2_normalize
from src.labeling.keybert_extractor import RepresentativePost, TopicKeyBERTResult
from src.schemas import TopicLabelResult

logger = logging.getLogger(__name__)

VAGUE_TOPIC_NAMES = frozenset(
    {
        "general",
        "general news",
        "general discussion",
        "news",
        "technology",
        "topic",
        "miscellaneous",
        "other",
        "random",
        "discussion",
        "discussions",
        "social media",
        "posts",
        "uncategorized",
    }
)

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise topic labeling assistant for a social media analytics system. "
    "Generate a concise, specific, human-readable label grounded STRICTLY in the provided "
    "KeyBERT keywords, representative posts, and metadata. "
    "Rules:\n"
    "1. NEVER invent or hallucinate entities, events, or facts absent from the input.\n"
    "2. Avoid overly broad or vague names like 'General News', 'Technology', or 'Discussion'.\n"
    "3. Return ONLY valid JSON with keys: "
    '"topic_name" (2-6 words), '
    '"description" (1-3 grounded sentences), '
    '"main_subject" (short specific subject phrase), '
    '"subtopics" (JSON array of 0-4 short strings).'
)


@dataclass(frozen=True)
class TriggerDecision:
    """Result of evaluating whether a topic requires a fresh LLM labeling call."""

    should_invoke: bool
    reason: str
    centroid_drift: float = 0.0
    keyword_turnover: float = 0.0


@dataclass
class CachedLabelSnapshot:
    """Retained label and semantic state used to detect substantial topic shifts."""

    label: TopicLabelResult
    centroid: Optional[List[float]] = None
    keywords: List[str] = field(default_factory=list)
    post_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label.model_dump(mode="json"),
            "centroid": list(self.centroid) if self.centroid is not None else None,
            "keywords": list(self.keywords),
            "post_count": int(self.post_count),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CachedLabelSnapshot":
        return cls(
            label=TopicLabelResult.model_validate(data["label"]),
            centroid=list(data["centroid"]) if data.get("centroid") is not None else None,
            keywords=[str(k) for k in data.get("keywords", [])],
            post_count=int(data.get("post_count", 0)),
        )


def compute_centroid_drift(
    old_centroid: Optional[Sequence[float]],
    new_centroid: Optional[Sequence[float]],
) -> float:
    """Cosine distance (1 - cos_sim) in [0, 2] between previous and current centroids."""
    if old_centroid is None or new_centroid is None:
        return 0.0
    a = np.asarray(old_centroid, dtype=np.float32).reshape(-1)
    b = np.asarray(new_centroid, dtype=np.float32).reshape(-1)
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    a_norm = l2_normalize(a)
    b_norm = l2_normalize(b)
    if float(np.linalg.norm(a_norm)) == 0.0 or float(np.linalg.norm(b_norm)) == 0.0:
        return 0.0
    cos_sim = float(np.clip(np.dot(a_norm, b_norm), -1.0, 1.0))
    return max(0.0, 1.0 - cos_sim)


def compute_keyword_turnover(
    old_keywords: Sequence[str],
    new_keywords: Sequence[str],
) -> float:
    """Jaccard distance (1 - |A & B| / |A | B|) measuring keyword vocabulary shift."""
    old_set = {k.strip().lower() for k in old_keywords if k and k.strip()}
    new_set = {k.strip().lower() for k in new_keywords if k and k.strip()}
    if not old_set and not new_set:
        return 0.0
    union = old_set | new_set
    if not union:
        return 0.0
    return 1.0 - (len(old_set & new_set) / len(union))


def _title_phrase(phrase: str) -> str:
    """Format a keyphrase into clean title case preserving acronyms."""
    words = phrase.strip().split()
    out: List[str] = []
    small = {"of", "and", "in", "on", "for", "to", "with", "at", "by", "from", "the", "a", "an"}
    for i, w in enumerate(words):
        if w.isupper() and len(w) >= 2:
            out.append(w)
        elif w.lower() in {"ai", "ps5", "ps4", "ps3", "ps2", "rpg", "jrpg", "mmo", "nasa", "nba", "nfl", "nhl", "mlb", "ufc", "f1", "ios", "pc", "vr", "llm", "dna", "rna"}:
            out.append(w.upper())
        elif i > 0 and w.lower() in small:
            out.append(w.lower())
        else:
            out.append(w.capitalize())
    return " ".join(out)


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from LLM text output (stripping markdown fences if present)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM output JSON root must be an object")
    return parsed


def _is_vague_name(name: str) -> bool:
    normalized = re.sub(r"\s+", " ", name.strip().lower())
    return not normalized or normalized in VAGUE_TOPIC_NAMES


class LLMTopicLabeler:
    """Configurable LLM topic labeler with trigger guard, caching, and grounded fallback."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        http_post: Optional[Callable[..., Any]] = None,
        cache_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.config = config or LLMConfig()
        self.system_prompt = system_prompt
        self._http_post = http_post or httpx.post
        self._cache: Dict[str, CachedLabelSnapshot] = {}
        self.cache_path = Path(cache_path) if cache_path else None
        if self.cache_path and self.cache_path.exists():
            self.load_cache(self.cache_path)

    def _resolve_api_key(self, provider: str) -> str:
        """Read API key strictly from config or environment variables (never hardcoded)."""
        if self.config.api_key:
            return self.config.api_key.strip()
        if provider == "gemini":
            return (os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
        if provider == "openai_compatible":
            return (os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
        return ""

    def _resolve_provider(self) -> Tuple[str, str]:
        """Return (active_provider, api_key), falling back cleanly if no key is configured."""
        configured = (self.config.provider or "fallback").strip().lower()
        if configured == "fallback":
            return "fallback", ""
        if configured == "ollama":
            return "ollama", ""
        api_key = self._resolve_api_key(configured)
        if not api_key:
            logger.info(
                "No API key set in environment for provider=%s; using grounded fallback labeler",
                configured,
            )
            return "fallback", ""
        return configured, api_key

    def should_relabel(
        self,
        topic_id: str,
        keywords: Sequence[str],
        centroid: Optional[Sequence[float]] = None,
        post_count: int = 0,
        evolution_event: Optional[str] = None,
        force_relabel: bool = False,
    ) -> TriggerDecision:
        """Decide whether to invoke the LLM or retain the cached label."""
        if force_relabel:
            return TriggerDecision(should_invoke=True, reason="forced_relabel")

        snapshot = self._cache.get(topic_id)
        if snapshot is None:
            return TriggerDecision(should_invoke=True, reason="new_topic")

        if evolution_event in {"split", "merge"}:
            return TriggerDecision(
                should_invoke=True,
                reason=f"evolution_{evolution_event}",
                centroid_drift=compute_centroid_drift(snapshot.centroid, centroid),
                keyword_turnover=compute_keyword_turnover(snapshot.keywords, keywords),
            )

        drift = compute_centroid_drift(snapshot.centroid, centroid)
        turnover = compute_keyword_turnover(snapshot.keywords, keywords)

        enough_posts = post_count >= self.config.min_posts_for_relabel
        if enough_posts and drift >= self.config.centroid_drift_threshold:
            return TriggerDecision(
                should_invoke=True,
                reason="centroid_drift",
                centroid_drift=drift,
                keyword_turnover=turnover,
            )

        if enough_posts and turnover >= self.config.keyword_turnover_threshold:
            return TriggerDecision(
                should_invoke=True,
                reason="keyword_turnover",
                centroid_drift=drift,
                keyword_turnover=turnover,
            )

        return TriggerDecision(
            should_invoke=False,
            reason="retained",
            centroid_drift=drift,
            keyword_turnover=turnover,
        )

    def build_prompt(
        self,
        topic_id: str,
        keywords: Sequence[str],
        representative_posts: Sequence[Union[RepresentativePost, Mapping[str, Any], str]],
        metadata: Optional[Mapping[str, Any]] = None,
        existing_label: Optional[TopicLabelResult] = None,
    ) -> str:
        """Build a strictly grounded user prompt from keywords, posts, and metadata."""
        kw_list = [str(k).strip() for k in keywords if str(k).strip()]
        post_lines: List[str] = []
        for idx, post in enumerate(representative_posts[:6], start=1):
            if isinstance(post, RepresentativePost):
                text = post.text
                meta_tag = f"[{post.platform}" + (f"/r/{post.subreddit}" if post.subreddit else "") + "]"
            elif isinstance(post, Mapping):
                text = str(post.get("text") or post.get("clean_text") or post.get("raw_text") or "")
                sr = post.get("subreddit", "")
                meta_tag = f"[{post.get('platform', 'reddit')}" + (f"/r/{sr}" if sr else "") + "]"
            else:
                text = str(post)
                meta_tag = "[post]"
            snippet = re.sub(r"\s+", " ", text).strip()[:280]
            if snippet:
                post_lines.append(f"{idx}. {meta_tag} {snippet}")

        meta_lines: List[str] = [f"Topic ID: {topic_id}"]
        if metadata:
            if "post_count" in metadata:
                meta_lines.append(f"Post Count: {metadata['post_count']}")
            if metadata.get("platform_distribution"):
                meta_lines.append(f"Platforms: {json.dumps(metadata['platform_distribution'], sort_keys=True)}")
            if metadata.get("subreddit_distribution"):
                meta_lines.append(f"Communities: {json.dumps(metadata['subreddit_distribution'], sort_keys=True)}")
        if existing_label is not None:
            meta_lines.append(f"Previous Label (re-evaluating due to shift): {existing_label.topic_name}")

        sections = [
            "=== Topic Metadata ===",
            "\n".join(meta_lines),
            "",
            "=== KeyBERT Semantic Keywords & Phrases ===",
            ", ".join(kw_list) if kw_list else "(none extracted)",
            "",
            "=== Representative Posts (closest to topic centroid) ===",
            "\n".join(post_lines) if post_lines else "(no representative posts provided)",
            "",
            "Respond with ONLY a JSON object containing keys: topic_name, description, main_subject, subtopics.",
        ]
        return "\n".join(sections)

    def _call_openai_compatible(self, user_prompt: str, api_key: str) -> Dict[str, Any]:
        base = (self.config.api_base or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = self._http_post(url, headers=headers, json=payload, timeout=self.config.timeout_seconds)
        resp.raise_for_status()
        body = resp.json()
        content = body["choices"][0]["message"]["content"]
        return _extract_json_object(content)

    def _call_gemini(self, user_prompt: str, api_key: str) -> Dict[str, Any]:
        base = (self.config.api_base or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        model = self.config.model or "gemini-2.0-flash"
        url = f"{base}/models/{model}:generateContent?key={api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": self.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        resp = self._http_post(url, json=payload, timeout=self.config.timeout_seconds)
        resp.raise_for_status()
        body = resp.json()
        content = body["candidates"][0]["content"]["parts"][0]["text"]
        return _extract_json_object(content)

    def _call_ollama(self, user_prompt: str) -> Dict[str, Any]:
        base = (self.config.api_base or "http://localhost:11434").rstrip("/")
        url = f"{base}/api/chat"
        payload = {
            "model": self.config.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.config.temperature},
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = self._http_post(url, json=payload, timeout=self.config.timeout_seconds)
        resp.raise_for_status()
        body = resp.json()
        content = body["message"]["content"]
        return _extract_json_object(content)

    def _generate_grounded_fallback(
        self,
        topic_id: str,
        keywords: Sequence[str],
        representative_posts: Sequence[Union[RepresentativePost, Mapping[str, Any], str]],
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Deterministic grounded label synthesis when no external LLM API key is active."""
        kw_clean = [str(k).strip() for k in keywords if str(k).strip()]
        # Prefer multiword semantic keyphrases for specificity
        multiword = [k for k in kw_clean if len(k.split()) >= 2]
        lead_terms = multiword[:2] if multiword else kw_clean[:2]

        sr_dist = (metadata or {}).get("subreddit_distribution") or {}
        dominant_sr = max(sr_dist.items(), key=lambda item: item[1])[0] if sr_dist else ""

        if len(lead_terms) >= 2:
            topic_name = f"{_title_phrase(lead_terms[0])} & {_title_phrase(lead_terms[1])}"
        elif len(lead_terms) == 1:
            primary = _title_phrase(lead_terms[0])
            if dominant_sr and dominant_sr.lower() not in primary.lower():
                topic_name = f"{primary} ({_title_phrase(dominant_sr)})"
            else:
                topic_name = f"{primary} Discussions"
        elif dominant_sr:
            topic_name = f"{_title_phrase(dominant_sr)} Community Highlights"
        else:
            topic_name = f"Clustered Discussion ({topic_id})"

        if _is_vague_name(topic_name):
            topic_name = f"{_title_phrase(dominant_sr or 'Focused')} Topic ({topic_id})"

        main_subject = _title_phrase(lead_terms[0]) if lead_terms else (
            _title_phrase(dominant_sr) if dominant_sr else f"Topic {topic_id}"
        )

        # Subtopics: distinct remaining keywords not identical to main_subject
        subtopics: List[str] = []
        seen_sub = {main_subject.lower()}
        for kw in kw_clean:
            formatted = _title_phrase(kw)
            if formatted.lower() not in seen_sub:
                subtopics.append(formatted)
                seen_sub.add(formatted.lower())
            if len(subtopics) >= 3:
                break

        # Build 1-2 grounded sentences referencing actual representative post snippets & keywords
        post_count = int((metadata or {}).get("post_count", len(representative_posts)))
        snippet_preview = ""
        for post in representative_posts[:1]:
            if isinstance(post, RepresentativePost):
                raw_snippet = post.text
            elif isinstance(post, Mapping):
                raw_snippet = str(post.get("text") or post.get("clean_text") or "")
            else:
                raw_snippet = str(post)
            cleaned_snip = re.sub(r"\s+", " ", raw_snippet).strip()
            if cleaned_snip:
                snippet_preview = cleaned_snip[:120].rstrip(".,;:")
                break

        kw_summary = ", ".join(kw_clean[:5]) if kw_clean else main_subject.lower()
        community_note = f" primarily in r/{dominant_sr}" if dominant_sr else ""
        desc = (
            f"Posts{community_note} ({post_count} posts) focused on {kw_summary}."
        )
        if snippet_preview:
            desc += f' Representative discussions include "{snippet_preview}".'

        return {
            "topic_name": topic_name,
            "description": desc,
            "main_subject": main_subject,
            "subtopics": subtopics,
        }

    def _validate_structured_payload(
        self,
        payload: Mapping[str, Any],
        fallback_payload: Mapping[str, Any],
    ) -> Tuple[str, str, str, List[str]]:
        """Validate LLM JSON output and guard against empty or vague labels."""
        raw_name = str(payload.get("topic_name", "")).strip()
        topic_name = fallback_payload["topic_name"] if _is_vague_name(raw_name) else raw_name

        raw_desc = str(payload.get("description", "")).strip()
        description = raw_desc if len(raw_desc) >= 12 else str(fallback_payload["description"])

        raw_subject = str(payload.get("main_subject", "")).strip()
        main_subject = raw_subject if raw_subject and not _is_vague_name(raw_subject) else str(fallback_payload["main_subject"])

        raw_subtopics = payload.get("subtopics", [])
        if isinstance(raw_subtopics, str):
            subtopics = [s.strip() for s in raw_subtopics.split(",") if s.strip()]
        elif isinstance(raw_subtopics, list):
            subtopics = [str(s).strip() for s in raw_subtopics if str(s).strip()]
        else:
            subtopics = list(fallback_payload.get("subtopics", []))
        return topic_name, description, main_subject, subtopics[:5]

    def label_topic(
        self,
        topic_id: str,
        keywords: Sequence[str],
        representative_posts: Sequence[Union[RepresentativePost, Mapping[str, Any], str]],
        representative_post_ids: Optional[Sequence[str]] = None,
        centroid: Optional[Sequence[float]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        evolution_event: Optional[str] = None,
        force_relabel: bool = False,
    ) -> TopicLabelResult:
        """Generate or retain a grounded TopicLabelResult respecting trigger & cache rules."""
        post_count = int((metadata or {}).get("post_count", len(representative_posts)))
        decision = self.should_relabel(
            topic_id=topic_id,
            keywords=keywords,
            centroid=centroid,
            post_count=post_count,
            evolution_event=evolution_event,
            force_relabel=force_relabel,
        )

        if not decision.should_invoke and topic_id in self._cache:
            cached_label = self._cache[topic_id].label
            return cached_label.model_copy(
                update={
                    "cached": True,
                    "trigger_reason": decision.reason,
                }
            )

        existing_label = self._cache[topic_id].label if topic_id in self._cache else None
        user_prompt = self.build_prompt(
            topic_id=topic_id,
            keywords=keywords,
            representative_posts=representative_posts,
            metadata=metadata,
            existing_label=existing_label,
        )
        fallback_payload = self._generate_grounded_fallback(
            topic_id=topic_id,
            keywords=keywords,
            representative_posts=representative_posts,
            metadata=metadata,
        )

        provider, api_key = self._resolve_provider()
        used_provider = provider
        used_model = self.config.model if provider != "fallback" else "grounded-keybert-synthesizer"
        raw_payload: Dict[str, Any]

        try:
            if provider == "openai_compatible":
                raw_payload = self._call_openai_compatible(user_prompt, api_key)
            elif provider == "gemini":
                raw_payload = self._call_gemini(user_prompt, api_key)
            elif provider == "ollama":
                raw_payload = self._call_ollama(user_prompt)
            else:
                raw_payload = fallback_payload
        except Exception as exc:
            logger.warning(
                "LLM provider=%s failed for topic_id=%s (%s); using grounded fallback",
                provider,
                topic_id,
                exc,
            )
            used_provider = "fallback"
            used_model = "grounded-keybert-synthesizer"
            raw_payload = fallback_payload

        topic_name, description, main_subject, subtopics = self._validate_structured_payload(
            raw_payload, fallback_payload
        )

        rep_ids: List[str]
        if representative_post_ids is not None:
            rep_ids = [str(pid) for pid in representative_post_ids]
        else:
            rep_ids = []
            for p in representative_posts:
                if isinstance(p, RepresentativePost):
                    rep_ids.append(p.post_id)
                elif isinstance(p, Mapping) and "post_id" in p:
                    rep_ids.append(str(p["post_id"]))

        result = TopicLabelResult(
            topic_id=topic_id,
            topic_name=topic_name,
            description=description,
            main_subject=main_subject,
            subtopics=subtopics,
            keywords=[str(k) for k in keywords],
            representative_post_ids=rep_ids,
            provider=used_provider,
            model_name=used_model,
            generated_at=datetime.now(timezone.utc),
            trigger_reason=decision.reason,
            cached=False,
        )

        centroid_list = (
            [float(x) for x in np.asarray(centroid, dtype=np.float32).reshape(-1)]
            if centroid is not None
            else None
        )
        self._cache[topic_id] = CachedLabelSnapshot(
            label=result,
            centroid=centroid_list,
            keywords=[str(k) for k in keywords],
            post_count=post_count,
        )
        if self.cache_path is not None:
            self.save_cache(self.cache_path)
        return result

    def label_from_keybert_result(
        self,
        kb_result: TopicKeyBERTResult,
        centroid: Optional[Sequence[float]] = None,
        evolution_event: Optional[str] = None,
        force_relabel: bool = False,
    ) -> TopicLabelResult:
        """Convenience wrapper accepting a TopicKeyBERTResult directly."""
        meta = dict(kb_result.metadata)
        meta["post_count"] = kb_result.post_count
        return self.label_topic(
            topic_id=kb_result.topic_id,
            keywords=kb_result.keywords,
            representative_posts=kb_result.representative_posts,
            representative_post_ids=kb_result.representative_post_ids,
            centroid=centroid,
            metadata=meta,
            evolution_event=evolution_event,
            force_relabel=force_relabel,
        )

    def get_cached(self, topic_id: str) -> Optional[TopicLabelResult]:
        snap = self._cache.get(topic_id)
        return snap.label if snap else None

    def save_cache(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {tid: snap.to_dict() for tid, snap in self._cache.items()}
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    def load_cache(self, path: Union[str, Path]) -> int:
        source = Path(path)
        if not source.exists():
            return 0
        raw = json.loads(source.read_text(encoding="utf-8"))
        self._cache = {
            str(tid): CachedLabelSnapshot.from_dict(entry)
            for tid, entry in raw.items()
        }
        return len(self._cache)
