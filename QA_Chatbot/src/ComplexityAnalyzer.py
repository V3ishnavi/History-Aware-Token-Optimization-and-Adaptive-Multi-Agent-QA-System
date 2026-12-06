import re
from typing import Dict, Any, List

class ComplexityAnalyzer:
    """
    Analyzes query complexity using a neural text-classification pipeline
    combined with contextual dependency and evidence heuristics.
    """
    _pipeline = None

    def __init__(self, model_name: str = "anasnassar/llm-query-complexity-classifier"):
        self.model_name = model_name
        self.clf = self._get_pipeline()

    @classmethod
    def _get_pipeline(cls, model_name: str = "anasnassar/llm-query-complexity-classifier"):
        if cls._pipeline is None:
            try:
                from transformers import pipeline
                cls._pipeline = pipeline(
                    "text-classification",
                    model=model_name,
                    device=-1,      # CPU
                    top_k=None,     # return all class scores
                )
            except Exception as e:
                print(f"[ComplexityAnalyzer] Warning: Neural model load failed ({e}). Fallback active.")
                cls._pipeline = None
        return cls._pipeline

    def _fallback_classification(self, query: str) -> Dict[str, float]:
        """
        Rule-based score estimator used if the neural model is loading or offline.
        """
        words = len(query.split())
        has_comparison = bool(re.search(r"\b(compare|contrast|difference|versus|vs)\b", query, re.IGNORECASE))
        has_deep_reasoning = bool(re.search(r"\b(why|how|explain|tradeoff|evaluate|architecture|implement)\b", query, re.IGNORECASE))

        if words > 25 or (has_comparison and has_deep_reasoning):
            return {"HIGH": 0.70, "MEDIUM": 0.22, "LOW": 0.08}
        elif words > 10 or has_comparison or has_deep_reasoning:
            return {"MEDIUM": 0.65, "HIGH": 0.20, "LOW": 0.15}
        else:
            return {"LOW": 0.75, "MEDIUM": 0.18, "HIGH": 0.07}

    def _detect_historical_dependency(self, query: str, recent_history: List[Dict[str, str]] = None) -> float:
        """
        Scores how strongly the query depends on prior conversation turns (0.0 to 1.0).
        """
        score = 0.0
        q_lower = query.lower()

        # Explicit reference phrases
        explicit_triggers = [
            r"\b(previous|previously|earlier|before|mentioned|discussed|we talked|you said)\b",
            r"\b(as above|last time|our conversation|as we said|as you told me)\b",
            r"\b(based on our|in our last|continue|what else|expand on that)\b"
        ]
        for pattern in explicit_triggers:
            if re.search(pattern, q_lower):
                score += 0.55

        # Anaphoric pronouns (it, them, those, that, these) especially in short queries
        pronoun_triggers = [r"\b(it|them|those|these|that one|the other one)\b"]
        for pattern in pronoun_triggers:
            if re.search(pattern, q_lower):
                score += 0.30

        # If user has an active chat history, add contextual baseline
        if recent_history and len(recent_history) > 0 and score > 0.0:
            score += 0.15

        return min(1.0, max(0.0, score))

    def _detect_evidence_requirement(self, query: str) -> float:
        """
        Scores requirement for factual evidence, documentation, or specific memories (0.0 to 1.0).
        """
        score = 0.15  # baseline
        q_lower = query.lower()

        patterns = [
            r"\b(compare|comparison|versus|vs|difference|differences)\b",
            r"\b(benchmark|metrics|accuracy|performance|budget|limitations|requirements)\b",
            r"\b(definition|documentation|docs|source|evidence|facts|verify|prove)\b",
            r"\b(my preferences|my project|my goals|my skills|my name|profile)\b"
        ]
        for pattern in patterns:
            if re.search(pattern, q_lower):
                score += 0.25

        return min(1.0, max(0.0, score))

    def _detect_reasoning_requirement(self, query: str, complexity_label: str) -> float:
        """
        Scores whether multi-step reasoning is required (0.0 to 1.0).
        """
        score = 0.20
        if complexity_label == "HIGH":
            score += 0.50
        elif complexity_label == "MEDIUM":
            score += 0.30

        q_lower = query.lower()
        reasoning_patterns = [
            r"\b(why|how|analyze|evaluate|derive|step-by-step|reason|tradeoff|pros and cons|optimize)\b",
            r"\b(recommend|architecture|design|decision|choose between|pros & cons)\b"
        ]
        for pattern in reasoning_patterns:
            if re.search(pattern, q_lower):
                score += 0.25

        return min(1.0, max(0.0, score))

    def analyze(self, query: str, recent_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        Performs comprehensive query complexity and dependency analysis.
        """
        # 1. Neural classification with graceful fallback
        clf = self.clf or self._get_pipeline(self.model_name)
        if clf:
            try:
                res = clf(query)
                # Res format: [[{'label': '...', 'score': ...}, ...]]
                entries = res[0] if isinstance(res, list) and isinstance(res[0], list) else res
                scores = {item["label"].upper(): float(item["score"]) for item in entries}
            except Exception as e:
                print(f"[ComplexityAnalyzer] Inference exception: {e}")
                scores = self._fallback_classification(query)
        else:
            scores = self._fallback_classification(query)

        # Determine dominant label
        complexity_label = max(scores.keys(), key=lambda k: scores[k])

        # 2. Heuristics & attributes
        words = query.strip().split()
        query_length = len(words)
        unique_concepts = len(set(re.findall(r"[A-Za-z0-9_]{3,}", query.lower())))

        history_dep = self._detect_historical_dependency(query, recent_history)
        evidence_req = self._detect_evidence_requirement(query)
        reasoning_req = self._detect_reasoning_requirement(query, complexity_label)

        return {
            "query": query,
            "complexity_label": complexity_label,
            "confidence_scores": scores,
            "query_length": query_length,
            "concept_count": unique_concepts,
            "historical_dependency": round(history_dep, 2),
            "evidence_requirement": round(evidence_req, 2),
            "reasoning_requirement": round(reasoning_req, 2),
        }
