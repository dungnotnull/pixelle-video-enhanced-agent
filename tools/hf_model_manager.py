"""
HuggingFace model manager: singleton registry with lazy loading, CUDA auto-detection,
and 600s idle unload timer. Provides unified encode/rerank/summarize/clip_score interface.
"""

from __future__ import annotations

import threading
from typing import Optional, List

import numpy as np

MODEL_REGISTRY = {
    "bge_large":        "BAAI/bge-large-en-v1.5",
    "bge_reranker":     "BAAI/bge-reranker-large",
    "minilm":           "sentence-transformers/all-MiniLM-L6-v2",
    "bart_cnn":         "facebook/bart-large-cnn",
    "clip":             "openai/clip-vit-large-patch14",
}

IDLE_UNLOAD_SECONDS = 600


class HFModelManager:
    _instance: Optional["HFModelManager"] = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: Optional[dict] = None):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True
        self._config = config or {}
        self._models = {}
        self._timers: dict = {}
        self._device = self._detect_device()

    def _detect_device(self) -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ── Encoding ─────────────────────────────────────────────────────────────

    def encode(self, text: str, model_key: str = "bge_large") -> np.ndarray:
        model = self._load_sentence_transformer(model_key)
        if model is None:
            return self._tfidf_fallback_encode(text)
        try:
            self._reset_idle_timer(model_key)
            vec = model.encode(text, normalize_embeddings=True)
            return np.array(vec, dtype=np.float32)
        except Exception:
            return self._tfidf_fallback_encode(text)

    def encode_batch(self, texts: List[str], model_key: str = "bge_large") -> List[np.ndarray]:
        if not texts:
            return []
        model = self._load_sentence_transformer(model_key)
        if model is None:
            return [self._tfidf_fallback_encode(t) for t in texts]
        try:
            self._reset_idle_timer(model_key)
            vecs = model.encode(texts, normalize_embeddings=True, batch_size=32)
            return [np.array(v, dtype=np.float32) for v in vecs]
        except Exception:
            return [self._tfidf_fallback_encode(t) for t in texts]

    def rerank(self, query: str, passages: List[str]) -> List[float]:
        if not passages:
            return []
        try:
            from sentence_transformers import CrossEncoder
            model_id = MODEL_REGISTRY["bge_reranker"]
            key = "bge_reranker"
            if key not in self._models:
                self._models[key] = CrossEncoder(model_id, max_length=512)
            self._reset_idle_timer(key)
            pairs = [[query, p] for p in passages]
            scores = self._models[key].predict(pairs).tolist()
            return [float(s) for s in scores]
        except Exception:
            return self._heuristic_rerank(query, passages)

    def summarize(self, text: str, max_length: int = 150) -> str:
        try:
            from transformers import pipeline
            key = "bart_cnn"
            if key not in self._models:
                self._models[key] = pipeline(
                    "summarization",
                    model=MODEL_REGISTRY["bart_cnn"],
                    device=0 if self._device == "cuda" else -1,
                )
            self._reset_idle_timer(key)
            truncated = text[:1024]
            result = self._models[key](
                truncated,
                max_length=max_length,
                min_length=30,
                do_sample=False,
            )
            return result[0]["summary_text"] if result else text[:200]
        except Exception:
            return text[:200]

    def clip_score_frame(self, frame_array: np.ndarray, text: str) -> float:
        """Compute CLIP similarity between a frame (H,W,C uint8) and text."""
        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel
            from PIL import Image

            key = "clip"
            if key not in self._models:
                self._models[key] = {
                    "model": CLIPModel.from_pretrained(MODEL_REGISTRY["clip"]),
                    "processor": CLIPProcessor.from_pretrained(MODEL_REGISTRY["clip"]),
                }
                if self._device == "cuda":
                    self._models[key]["model"] = self._models[key]["model"].to("cuda")

            self._reset_idle_timer(key)
            model = self._models[key]["model"]
            processor = self._models[key]["processor"]

            pil_img = Image.fromarray(frame_array.astype(np.uint8))
            inputs = processor(text=[text], images=[pil_img], return_tensors="pt", padding=True)
            if self._device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                score = outputs.logits_per_image[0][0].item() / 100.0

            return float(score)
        except Exception:
            return 0.25  # neutral fallback

    def preload(self, model_keys: Optional[List[str]] = None):
        keys = model_keys or ["minilm", "bge_large"]
        for key in keys:
            if key in ("bge_large", "minilm"):
                self._load_sentence_transformer(key)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _load_sentence_transformer(self, key: str):
        if key in self._models:
            return self._models[key]
        model_id = MODEL_REGISTRY.get(key)
        if not model_id:
            return None
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_id, device=self._device)
            self._models[key] = model
            return model
        except Exception:
            return None

    def _reset_idle_timer(self, key: str):
        if key in self._timers:
            self._timers[key].cancel()
        timer = threading.Timer(IDLE_UNLOAD_SECONDS, self._unload_model, args=[key])
        timer.daemon = True
        timer.start()
        self._timers[key] = timer

    def _unload_model(self, key: str):
        if key in self._models:
            del self._models[key]
        if key in self._timers:
            del self._timers[key]

    def _tfidf_fallback_encode(self, text: str, dim: int = 1024) -> np.ndarray:
        """Deterministic TF-IDF-style fallback embedding."""
        tokens = text.lower().split()
        vec = np.zeros(dim, dtype=np.float32)
        for i, tok in enumerate(tokens[:dim]):
            hash_val = hash(tok) % dim
            vec[hash_val] += 1.0 / (i + 1)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def _heuristic_rerank(self, query: str, passages: List[str]) -> List[float]:
        """Keyword overlap heuristic when CrossEncoder unavailable."""
        query_words = set(query.lower().split())
        scores = []
        for p in passages:
            p_words = set(p.lower().split())
            overlap = len(query_words & p_words) / max(len(query_words), 1)
            scores.append(overlap)
        return scores
