from typing import List
import numpy as np

class EmbeddingEngine:
    """
    Lightweight embedding engine using sentence-transformers/all-MiniLM-L6-v2
    via transformers feature-extraction pipeline. Produces 384-dimensional dense vectors.
    """
    _pipeline = None

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.pipeline = self._get_pipeline()

    @classmethod
    def _get_pipeline(cls, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if cls._pipeline is None:
            try:
                from transformers import pipeline
                cls._pipeline = pipeline(
                    "feature-extraction",
                    model=model_name,
                    device=-1,
                )
            except Exception as e:
                print(f"[EmbeddingEngine] Warning: Neural embedding load failed ({e}). Fallback active.")
                cls._pipeline = None
        return cls._pipeline

    def encode(self, text: str) -> List[float]:
        """
        Encodes a string into a normalized 384-dimensional dense embedding vector.
        """
        if not text:
            return [0.0] * 384

        pipeline = self.pipeline or self._get_pipeline(self.model_name)
        if pipeline:
            try:
                features = pipeline(text)
                # features has shape [1, seq_len, 384]
                tokens_emb = features[0]
                vec = np.mean(tokens_emb, axis=0)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                return vec.tolist()
            except Exception as e:
                print(f"[EmbeddingEngine] Encoding exception: {e}")

        # Deterministic hashing fallback for offline/test environments
        vec = np.zeros(384, dtype=float)
        for i, word in enumerate(text.lower().split()):
            idx = abs(hash(word)) % 384
            vec[idx] += 1.0 / (i + 1)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """
        Computes cosine similarity between two unit vectors.
        """
        if not vec1 or not vec2:
            return 0.0
        v1 = np.array(vec1, dtype=float)
        v2 = np.array(vec2, dtype=float)
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(np.dot(v1, v2) / (n1 * n2))
