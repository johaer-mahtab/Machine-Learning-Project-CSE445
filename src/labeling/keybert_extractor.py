"""Topic-scoped KeyBERT keyword extraction and representative post selection.

Methodological guarantees:
- Shares the configured Sentence-BERT backbone (``sentence-transformers/all-MiniLM-L6-v2``)
  for semantic similarity ranking instead of relying on term frequency alone.
- Operates STRICTLY on the posts belonging to each topic (never arbitrary global samples).
- Extracts multiword keyphrases (n-grams 1..3 by default) with MMR diversity and
  stopword/social-media boilerplate noise filtering.
- Selects representative posts closest to the topic centroid (cosine similarity).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.config import KeyBERTConfig
from src.embeddings.sbert import SBERTEmbedder, clean_text_for_embedding, l2_normalize

logger = logging.getLogger(__name__)

# Domain/social-media boilerplate excluded from topic keyphrases
SOCIAL_BOILERPLATE_STOPWORDS = frozenset(
    {
        "reddit",
        "subreddit",
        "post",
        "posts",
        "thread",
        "threads",
        "comment",
        "comments",
        "upvote",
        "downvote",
        "karma",
        "mod",
        "mods",
        "moderator",
        "http",
        "https",
        "www",
        "com",
        "org",
        "net",
        "amp",
        "deleted",
        "removed",
        "edit",
        "tldr",
        "eli5",
        "ama",
        "anyone",
        "someone",
        "everyone",
        "people",
        "thing",
        "things",
        "really",
        "just",
        "like",
        "know",
        "think",
        "want",
        "need",
        "make",
        "makes",
        "good",
        "great",
        "best",
        "better",
        "new",
        "today",
        "time",
        "year",
        "years",
        "day",
        "days",
        "week",
        "question",
        "questions",
        "help",
        "looking",
        "feel",
        "feels",
        "does",
        "did",
        "don",
        "didn",
        "doesn",
        "isn",
        "aren",
        "wasn",
        "weren",
        "won",
        "wouldn",
        "couldn",
        "shouldn",
        "ve",
        "ll",
        "re",
        "got",
        "getting",
        "going",
        "say",
        "said",
        "way",
        "lot",
        "actually",
        "probably",
        "maybe",
    }
)

COMBINED_STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | SOCIAL_BOILERPLATE_STOPWORDS
_NUMERIC_ONLY_RE = re.compile(r"^\d+([.,]\d+)?$")
_TOKEN_VALID_RE = re.compile(r"^[a-z0-9][a-z0-9\-']*$")


@dataclass(frozen=True)
class RepresentativePost:
    """A post selected as semantically closest to a topic's centroid."""

    post_id: str
    text: str
    similarity: float
    timestamp: str = ""
    platform: str = "reddit"
    subreddit: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "post_id": self.post_id,
            "text": self.text,
            "similarity": round(float(self.similarity), 6),
            "timestamp": self.timestamp,
            "platform": self.platform,
            "subreddit": self.subreddit,
        }


@dataclass
class TopicKeyBERTResult:
    """Topic-scoped keywords, scores, centroid, and representative posts."""

    topic_id: str
    post_count: int
    keywords: List[str] = field(default_factory=list)
    keyword_scores: List[Tuple[str, float]] = field(default_factory=list)
    representative_posts: List[RepresentativePost] = field(default_factory=list)
    representative_post_ids: List[str] = field(default_factory=list)
    scoped_post_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "post_count": self.post_count,
            "keywords": list(self.keywords),
            "keyword_scores": [[kw, round(float(sc), 6)] for kw, sc in self.keyword_scores],
            "representative_post_ids": list(self.representative_post_ids),
            "representative_posts": [p.to_dict() for p in self.representative_posts],
            "scoped_post_ids": list(self.scoped_post_ids),
            "metadata": dict(self.metadata),
        }


def _resolve_id_lookup(mapping: Mapping[str, Any], post_id: Any) -> Tuple[Optional[str], Optional[Any]]:
    """Resolve post_id across raw ('42') and namespaced ('reddit:42') keys."""
    pid = str(post_id).strip()
    if pid in mapping:
        return pid, mapping[pid]
    if ":" in pid:
        suffix = pid.split(":")[-1]
        if suffix in mapping:
            return pid, mapping[suffix]
    else:
        prefixed = f"reddit:{pid}"
        if prefixed in mapping:
            return pid, mapping[prefixed]
    return None, None


def _extract_post_info(post_id: str, obj: Any) -> Tuple[str, str, str, str]:
    """Return (text, timestamp, platform, subreddit) from a dict or schema object."""
    if isinstance(obj, str):
        return obj, "", "reddit", ""
    if isinstance(obj, dict):
        text = obj.get("clean_text") or obj.get("text") or obj.get("raw_text") or ""
        ts = obj.get("timestamp")
        platform = obj.get("platform") or "reddit"
        meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
        subreddit = obj.get("subreddit") or meta.get("subreddit", "")
        return str(text), "" if ts is None else str(ts), str(platform), str(subreddit)
    text = (
        getattr(obj, "clean_text", None)
        or getattr(obj, "text", None)
        or getattr(obj, "raw_text", None)
        or ""
    )
    ts = getattr(obj, "timestamp", None)
    platform = getattr(obj, "platform", "reddit") or "reddit"
    meta = getattr(obj, "metadata", None)
    subreddit = getattr(obj, "subreddit", None)
    if not subreddit and isinstance(meta, dict):
        subreddit = meta.get("subreddit", "")
    return str(text), "" if ts is None else str(ts), str(platform), "" if subreddit is None else str(subreddit)


def _is_valid_candidate(phrase: str, stopwords: frozenset[str]) -> bool:
    """Filter stopwords, pure numbers, single-character noise, and boilerplate."""
    tokens = phrase.strip().lower().split()
    if not tokens:
        return False
    # Reject if all tokens are stopwords or numeric
    meaningful = [
        tok
        for tok in tokens
        if tok not in stopwords and not _NUMERIC_ONLY_RE.match(tok) and len(tok) >= 2
    ]
    if not meaningful:
        return False
    # Avoid leading/trailing stopwords in multiword phrases
    if tokens[0] in stopwords or tokens[-1] in stopwords:
        return False
    if any(not _TOKEN_VALID_RE.match(tok) for tok in tokens):
        return False
    return True


def _mmr_select(
    doc_embedding: np.ndarray,
    candidate_embeddings: np.ndarray,
    candidates: Sequence[str],
    top_n: int,
    diversity: float = 0.5,
) -> List[Tuple[str, float]]:
    """Maximal Marginal Relevance (MMR) selection matching KeyBERT's formulation."""
    if len(candidates) == 0 or top_n <= 0:
        return []

    doc_vec = l2_normalize(doc_embedding.reshape(1, -1))
    cand_vecs = l2_normalize(candidate_embeddings)
    doc_sims = (cand_vecs @ doc_vec.T).reshape(-1)
    cand_sims = cand_vecs @ cand_vecs.T

    # Mild preference bonus for informative multiword phrases when similarities tie closely
    word_counts = np.array([len(c.split()) for c in candidates], dtype=np.float32)
    multiword_bonus = np.where(word_counts >= 2, 0.02, 0.0)
    adjusted_doc_sims = doc_sims + multiword_bonus

    selected_idx: List[int] = [int(np.argmax(adjusted_doc_sims))]
    remaining_idx: List[int] = [i for i in range(len(candidates)) if i != selected_idx[0]]

    target_k = min(top_n, len(candidates))
    while len(selected_idx) < target_k and remaining_idx:
        cand_to_doc = adjusted_doc_sims[remaining_idx]
        cand_to_selected = np.max(cand_sims[np.ix_(remaining_idx, selected_idx)], axis=1)
        mmr_scores = (1.0 - diversity) * cand_to_doc - diversity * cand_to_selected
        best_pos = int(np.argmax(mmr_scores))
        chosen = remaining_idx.pop(best_pos)
        selected_idx.append(chosen)

    results = [(candidates[idx], float(doc_sims[idx])) for idx in selected_idx]
    results.sort(key=lambda item: item[1], reverse=True)
    return results


def _deduplicate_redundant_phrases(
    scored_phrases: Sequence[Tuple[str, float]],
    top_n: int,
) -> List[Tuple[str, float]]:
    """Suppress near-duplicate unigram/bigram variants already covered by a stronger phrase."""
    kept: List[Tuple[str, float]] = []
    kept_token_sets: List[set[str]] = []

    for phrase, score in scored_phrases:
        tokens = set(phrase.lower().split())
        redundant = False
        for existing_tokens in kept_token_sets:
            if tokens == existing_tokens:
                redundant = True
                break
            # Skip a single-word subset of an already kept phrase (e.g. 'mars' when 'mars rover' kept)
            if len(tokens) == 1 and tokens.issubset(existing_tokens):
                redundant = True
                break
        if not redundant:
            kept.append((phrase, score))
            kept_token_sets.append(tokens)
        if len(kept) >= top_n:
            break
    return kept


def select_representative_posts(
    topic_post_ids: Sequence[Any],
    posts_by_id: Mapping[str, Any],
    embeddings_by_id: Mapping[str, np.ndarray],
    centroid: Optional[np.ndarray] = None,
    top_k: int = 5,
) -> List[RepresentativePost]:
    """Select the posts within ``topic_post_ids`` closest to the topic centroid."""
    if not topic_post_ids or top_k <= 0:
        return []

    resolved_ids: List[str] = []
    vectors: List[np.ndarray] = []
    post_infos: List[Tuple[str, str, str, str]] = []

    seen: set[str] = set()
    for raw_pid in topic_post_ids:
        pid = str(raw_pid).strip()
        if pid in seen:
            continue
        seen.add(pid)
        _, vec = _resolve_id_lookup(embeddings_by_id, pid)
        _, post_obj = _resolve_id_lookup(posts_by_id, pid)
        if vec is None or post_obj is None:
            continue
        resolved_ids.append(pid)
        vectors.append(np.asarray(vec, dtype=np.float32).reshape(-1))
        post_infos.append(_extract_post_info(pid, post_obj))

    if not vectors:
        return []

    mat = l2_normalize(np.vstack(vectors))
    if centroid is not None:
        center = l2_normalize(np.asarray(centroid, dtype=np.float32).reshape(-1))
    else:
        center = l2_normalize(np.mean(mat, axis=0))

    sims = (mat @ center).reshape(-1)
    order = np.argsort(-sims)[: min(top_k, len(resolved_ids))]

    reps: List[RepresentativePost] = []
    for idx in order:
        text, ts, platform, subreddit = post_infos[int(idx)]
        reps.append(
            RepresentativePost(
                post_id=resolved_ids[int(idx)],
                text=text,
                similarity=float(sims[int(idx)]),
                timestamp=ts,
                platform=platform,
                subreddit=subreddit,
            )
        )
    return reps


class KeyBERTExtractor:
    """Topic-scoped KeyBERT extractor sharing the SBERT embedding backbone."""

    def __init__(
        self,
        embedder: Optional[SBERTEmbedder] = None,
        config: Optional[KeyBERTConfig] = None,
        extra_stopwords: Optional[Iterable[str]] = None,
        use_keybert_library: bool = True,
    ) -> None:
        self.embedder = embedder or SBERTEmbedder()
        self.config = config or KeyBERTConfig()
        self.stopwords = COMBINED_STOPWORDS | frozenset(
            w.lower().strip() for w in (extra_stopwords or []) if w
        )
        self._use_keybert_library = use_keybert_library
        self._kb_model: Any = None

    def _get_native_keybert(self) -> Any:
        """Lazily initialize KeyBERT sharing the exact SBERT backend if installed."""
        if not self._use_keybert_library:
            return None
        if self._kb_model is not None:
            return self._kb_model
        try:
            from keybert import KeyBERT
            from sentence_transformers import SentenceTransformer

            backend = self.embedder._get_backend()
            if isinstance(backend, SentenceTransformer):
                self._kb_model = KeyBERT(model=backend)
                return self._kb_model
        except ImportError:
            logger.debug("keybert package not installed locally; using SBERT-backed MMR extractor")
        except Exception as exc:
            logger.warning("Falling back to SBERT-backed MMR extractor: %s", exc)
        return None

    def _extract_candidates(self, topic_texts: Sequence[str]) -> List[str]:
        cleaned_docs = [clean_text_for_embedding(t).lower() for t in topic_texts if t and t.strip()]
        if not cleaned_docs:
            return []
        vectorizer = CountVectorizer(
            ngram_range=(self.config.ngram_min, self.config.ngram_max),
            stop_words=list(self.stopwords),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-']{1,}\b",
            max_features=300,
        )
        try:
            vectorizer.fit(cleaned_docs)
            raw_candidates = list(vectorizer.get_feature_names_out())
        except ValueError:
            # All tokens filtered out (e.g., very short/stopword-only posts)
            return []
        return [c for c in raw_candidates if _is_valid_candidate(c, self.stopwords)]

    def extract_keywords_from_texts(
        self,
        topic_texts: Sequence[str],
        topic_embedding: Optional[np.ndarray] = None,
        top_n: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        """Extract semantically ranked n-gram keyphrases strictly from ``topic_texts``."""
        cleaned = [clean_text_for_embedding(t) for t in topic_texts if t and str(t).strip()]
        if not cleaned:
            return []

        k = top_n or self.config.top_n
        candidates = self._extract_candidates(cleaned)
        if not candidates:
            return []

        aggregated_doc = " . ".join(cleaned)

        # Prefer official KeyBERT library with shared SBERT model when available
        kb = self._get_native_keybert()
        if kb is not None:
            try:
                raw_kw = kb.extract_keywords(
                    aggregated_doc,
                    candidates=candidates,
                    keyphrase_ngram_range=(self.config.ngram_min, self.config.ngram_max),
                    stop_words=list(self.stopwords),
                    use_mmr=self.config.use_mmr,
                    diversity=self.config.diversity,
                    top_n=min(k * 2, len(candidates)),
                )
                scored = [(str(kw), float(sc)) for kw, sc in raw_kw if _is_valid_candidate(str(kw), self.stopwords)]
                return _deduplicate_redundant_phrases(scored, top_n=k)
            except Exception as exc:
                logger.warning("KeyBERT library call failed, falling back to SBERT MMR: %s", exc)

        # Exact SBERT-backed KeyBERT semantic similarity + MMR formulation
        cand_embeddings = self.embedder.embed_texts(candidates, clean=False)
        if topic_embedding is not None:
            doc_emb = l2_normalize(np.asarray(topic_embedding, dtype=np.float32).reshape(-1))
        else:
            # Compute semantic topic vector from the topic's own texts (aggregated doc)
            doc_emb = self.embedder.embed_texts([aggregated_doc], clean=False)[0]

        if self.config.use_mmr:
            scored = _mmr_select(
                doc_embedding=doc_emb,
                candidate_embeddings=cand_embeddings,
                candidates=candidates,
                top_n=min(k * 2, len(candidates)),
                diversity=self.config.diversity,
            )
        else:
            sims = (l2_normalize(cand_embeddings) @ doc_emb.reshape(-1, 1)).reshape(-1)
            order = np.argsort(-sims)[: min(k * 2, len(candidates))]
            scored = [(candidates[int(i)], float(sims[int(i)])) for i in order]

        return _deduplicate_redundant_phrases(scored, top_n=k)

    def extract_topic_representation(
        self,
        topic_id: str,
        topic_post_ids: Sequence[Any],
        posts_by_id: Mapping[str, Any],
        embeddings_by_id: Optional[Mapping[str, np.ndarray]] = None,
        centroid: Optional[np.ndarray] = None,
        top_n: Optional[int] = None,
        representative_count: Optional[int] = None,
    ) -> TopicKeyBERTResult:
        """Extract keywords & representative posts STRICTLY from ``topic_post_ids``."""
        scoped_ids: List[str] = []
        scoped_texts: List[str] = []
        scoped_embeddings: Dict[str, np.ndarray] = {}
        subreddit_dist: Dict[str, int] = {}
        platform_dist: Dict[str, int] = {}

        seen: set[str] = set()
        for raw_pid in topic_post_ids:
            pid = str(raw_pid).strip()
            if pid in seen:
                continue
            seen.add(pid)
            _, post_obj = _resolve_id_lookup(posts_by_id, pid)
            if post_obj is None:
                continue
            text, _ts, platform, subreddit = _extract_post_info(pid, post_obj)
            scoped_ids.append(pid)
            scoped_texts.append(text)
            platform_dist[platform] = platform_dist.get(platform, 0) + 1
            if subreddit:
                subreddit_dist[subreddit] = subreddit_dist.get(subreddit, 0) + 1
            if embeddings_by_id is not None:
                _, vec = _resolve_id_lookup(embeddings_by_id, pid)
                if vec is not None:
                    scoped_embeddings[pid] = np.asarray(vec, dtype=np.float32).reshape(-1)

        if not scoped_ids:
            return TopicKeyBERTResult(
                topic_id=topic_id,
                post_count=0,
                keywords=[],
                keyword_scores=[],
                representative_posts=[],
                representative_post_ids=[],
                scoped_post_ids=[],
                metadata={"platform_distribution": {}, "subreddit_distribution": {}},
            )

        # Compute embeddings for topic posts if not supplied
        if len(scoped_embeddings) < len(scoped_ids):
            missing_ids = [pid for pid in scoped_ids if pid not in scoped_embeddings]
            missing_texts = [
                scoped_texts[scoped_ids.index(pid)] for pid in missing_ids
            ]
            computed = self.embedder.embed_texts(missing_texts, clean=True)
            for pid, vec in zip(missing_ids, computed):
                scoped_embeddings[pid] = vec

        if centroid is not None:
            topic_centroid = l2_normalize(np.asarray(centroid, dtype=np.float32).reshape(-1))
        else:
            mat = np.vstack([scoped_embeddings[pid] for pid in scoped_ids])
            topic_centroid = l2_normalize(np.mean(mat, axis=0))

        keyword_scores = self.extract_keywords_from_texts(
            topic_texts=scoped_texts,
            topic_embedding=topic_centroid,
            top_n=top_n,
        )
        rep_posts = select_representative_posts(
            topic_post_ids=scoped_ids,
            posts_by_id=posts_by_id,
            embeddings_by_id=scoped_embeddings,
            centroid=topic_centroid,
            top_k=representative_count or self.config.representative_posts_count,
        )

        return TopicKeyBERTResult(
            topic_id=topic_id,
            post_count=len(scoped_ids),
            keywords=[kw for kw, _ in keyword_scores],
            keyword_scores=keyword_scores,
            representative_posts=rep_posts,
            representative_post_ids=[p.post_id for p in rep_posts],
            scoped_post_ids=scoped_ids,
            metadata={
                "platform_distribution": platform_dist,
                "subreddit_distribution": subreddit_dist,
            },
        )


def load_topic_keywords_artifact(path: Union[str, Path]) -> Dict[str, TopicKeyBERTResult]:
    """Load Colab-generated ``artifacts/topic_keywords.json`` into TopicKeyBERTResult objects."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Topic keywords artifact not found: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    topics_raw = raw.get("topics", raw) if isinstance(raw, dict) else raw

    results: Dict[str, TopicKeyBERTResult] = {}
    items = topics_raw.values() if isinstance(topics_raw, dict) else topics_raw
    for item in items:
        tid = str(item["topic_id"])
        rep_posts = [
            RepresentativePost(
                post_id=str(rp["post_id"]),
                text=str(rp.get("text", "")),
                similarity=float(rp.get("similarity", 0.0)),
                timestamp=str(rp.get("timestamp", "")),
                platform=str(rp.get("platform", "reddit")),
                subreddit=str(rp.get("subreddit", "")),
            )
            for rp in item.get("representative_posts", [])
        ]
        kw_scores = [(str(k), float(s)) for k, s in item.get("keyword_scores", [])]
        results[tid] = TopicKeyBERTResult(
            topic_id=tid,
            post_count=int(item.get("post_count", 0)),
            keywords=[str(k) for k in item.get("keywords", [k for k, _ in kw_scores])],
            keyword_scores=kw_scores,
            representative_posts=rep_posts,
            representative_post_ids=[
                str(pid) for pid in item.get("representative_post_ids", [p.post_id for p in rep_posts])
            ],
            scoped_post_ids=[str(pid) for pid in item.get("scoped_post_ids", [])],
            metadata=dict(item.get("metadata", {})),
        )
    return results
