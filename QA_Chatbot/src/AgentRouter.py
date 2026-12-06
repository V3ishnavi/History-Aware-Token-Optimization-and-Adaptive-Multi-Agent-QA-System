"""
AgentRouter — Adaptive Agent Activation Using Marginal Value of Information (MVOI).

For each agent the router estimates:
    MVOI_i = (w_i . x) / C_i

where:
  x  = 13-dimensional feature vector assembled from ComplexityAnalyzer output
       + context signals (no rule-based thresholds inside the vector itself)
  w_i = per-agent learned weight vector, updated online after each turn
  C_i = estimated cost (EMA of real token usage, initialised from priors)

Activation:  agent i fires  iff  MVOI_i >= threshold_i
Override:    Verifier is force-activated when temporal memory contains 'disputed' facts.
Guarantee:   At least one agent always fires (highest MVOI wins if all below threshold).
"""

from __future__ import annotations

import json
import os
from typing import Dict, Any, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AGENTS = ["memory", "retriever", "reasoning", "verifier"]

# 13 feature names (must match _build_feature_vector exactly)
FEATURE_NAMES = [
    "high_score",          # 0
    "medium_score",        # 1
    "low_score",           # 2
    "historical_dep",      # 3
    "evidence_req",        # 4
    "reasoning_req",       # 5
    "query_len_norm",      # 6
    "concept_count_norm",  # 7
    "has_temporal_records",# 8
    "budget_fraction",     # 9
    "turn_index_norm",     # 10
    "past_delta_ema",      # 11
    # feature 12 is C_i (denominator), not in w_i dot product
]

N_FEATURES = len(FEATURE_NAMES)  # 12

# Initial weight vectors — domain-prior seeded, NOT random, NOT rule-based
# Each weight reflects how strongly that feature predicts quality gain for that agent.
_INITIAL_WEIGHTS: Dict[str, List[float]] = {
    #              high   med   low   hist  evid  reas  qlen  conc  tmem  bfrac turn  pdelta
    "memory":    [0.15, 0.10, 0.00, 0.60, 0.10, 0.05, 0.05, 0.05, 0.50, 0.10, 0.20, 0.55],
    "retriever": [0.30, 0.20, 0.00, 0.10, 0.50, 0.15, 0.10, 0.25, 0.10, 0.10, 0.05, 0.35],
    "reasoning": [0.50, 0.30, 0.00, 0.05, 0.10, 0.60, 0.10, 0.15, 0.00, 0.10, 0.05, 0.50],
    "verifier":  [0.40, 0.20, 0.00, 0.05, 0.10, 0.30, 0.05, 0.05, 0.20, 0.10, 0.05, 0.30],
}

# Activation thresholds per agent — tuned to avoid unnecessary activation on simple queries
_INITIAL_THRESHOLDS: Dict[str, float] = {
    "memory":    0.18,
    "retriever": 0.12,
    "reasoning": 0.20,
    "verifier":  0.14,
}

# Online learning rate for weight updates
_LEARNING_RATE = 0.02

# Weight persistence file (so learned weights survive restarts)
_WEIGHTS_FILE = os.path.join(os.path.dirname(__file__), ".mvoi_weights.json")


class AgentRouter:
    """
    Learns which agents to activate per query using a continuously updated
    linear MVOI model. No rule-based branching on keywords.
    """

    def __init__(self, feedback_logger, database):
        self.feedback_logger = feedback_logger
        self.database = database
        self.weights: Dict[str, np.ndarray] = {}
        self.thresholds: Dict[str, float] = {}
        self._load_weights()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_weights(self):
        """Load learned weights from disk; fall back to priors on first run."""
        loaded = {}
        try:
            if os.path.exists(_WEIGHTS_FILE):
                with open(_WEIGHTS_FILE, "r") as f:
                    loaded = json.load(f)
        except Exception:
            loaded = {}

        for agent in AGENTS:
            if agent in loaded and "weights" in loaded[agent]:
                w = np.array(loaded[agent]["weights"], dtype=float)
                if len(w) == N_FEATURES:
                    self.weights[agent] = w
                    self.thresholds[agent] = float(loaded[agent].get("threshold", _INITIAL_THRESHOLDS[agent]))
                    continue
            self.weights[agent] = np.array(_INITIAL_WEIGHTS[agent], dtype=float)
            self.thresholds[agent] = _INITIAL_THRESHOLDS[agent]

    def _save_weights(self):
        """Persist updated weights to disk."""
        try:
            payload = {
                agent: {
                    "weights": self.weights[agent].tolist(),
                    "threshold": self.thresholds[agent],
                }
                for agent in AGENTS
            }
            with open(_WEIGHTS_FILE, "w") as f:
                json.dump(payload, f)
        except Exception as e:
            print(f"[AgentRouter] Weight save warning: {e}")

    # ------------------------------------------------------------------
    # Feature vector
    # ------------------------------------------------------------------

    def _build_feature_vector(
        self,
        analysis: Dict[str, Any],
        context_signals: Dict[str, Any],
        agent_name: str,
    ) -> np.ndarray:
        """
        Assembles the 12-dimensional feature vector x for one agent.
        All values are floats in [0, 1] — continuous, not binary flags.
        """
        scores = analysis.get("confidence_scores", {})
        ema = self.feedback_logger.get_ema_stats(agent_name, conversation_id=context_signals.get("conversation_id"))

        x = np.array([
            float(scores.get("HIGH", 0.0)),                                   # 0
            float(scores.get("MEDIUM", 0.0)),                                  # 1
            float(scores.get("LOW", 0.0)),                                     # 2
            float(analysis.get("historical_dependency", 0.0)),                 # 3
            float(analysis.get("evidence_requirement", 0.0)),                  # 4
            float(analysis.get("reasoning_requirement", 0.0)),                 # 5
            min(1.0, float(analysis.get("query_length", 0)) / 50.0),          # 6
            min(1.0, float(analysis.get("concept_count", 0)) / 20.0),         # 7
            float(context_signals.get("has_temporal_records", 0.0)),           # 8
            min(1.0, float(context_signals.get("remaining_budget", 5000)) / 5000.0),  # 9
            min(1.0, float(context_signals.get("turn_index", 0)) / 20.0),     # 10
            float(ema.get("delta", 0.4)),                                      # 11 — past utility EMA
        ], dtype=float)

        return x

    # ------------------------------------------------------------------
    # MVOI scoring
    # ------------------------------------------------------------------

    def _score_agent(
        self,
        agent_name: str,
        feature_vec: np.ndarray,
        context_signals: Dict[str, Any],
    ) -> float:
        """
        Computes MVOI_i = (w_i . x) / C_i  for one agent.
        """
        w = self.weights[agent_name]
        numerator = float(np.dot(w, feature_vec))
        numerator = max(0.0, numerator)  # clip to non-negative

        ema = self.feedback_logger.get_ema_stats(agent_name, conversation_id=context_signals.get("conversation_id"))
        C_i = max(1.0, ema.get("cost", 60.0))

        return round(numerator / C_i, 6)

    # ------------------------------------------------------------------
    # Routing decision
    # ------------------------------------------------------------------

    def route(
        self,
        analysis: Dict[str, Any],
        context_signals: Dict[str, Any],
        retrieved_records: List[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Decides which agents to activate.

        Args:
            analysis:         Output of ComplexityAnalyzer.analyze()
            context_signals:  Dict with keys:
                                - conversation_id (int)
                                - remaining_budget (int)
                                - turn_index (int)
                                - has_temporal_records (float 0/1)
            retrieved_records: Temporal memory records from last retrieval

        Returns:
            Dict with:
                - routing: {agent_name: bool}
                - scores:  {agent_name: float}  (MVOI scores)
                - features:{agent_name: list}   (feature vectors, for debugging)
                - forced:  list of agent names that were force-activated
        """
        scores: Dict[str, float] = {}
        features: Dict[str, list] = {}
        routing: Dict[str, bool] = {}

        for agent in AGENTS:
            x = self._build_feature_vector(analysis, context_signals, agent)
            features[agent] = x.tolist()
            scores[agent] = self._score_agent(agent, x, context_signals)
            routing[agent] = scores[agent] >= self.thresholds[agent]

        # -- Force-activation overrides --
        forced = []

        # 1. Verifier: force-on when temporal memory has a disputed fact
        if retrieved_records:
            has_disputed = any(r.get("status") == "disputed" for r in retrieved_records)
            if has_disputed and not routing["verifier"]:
                routing["verifier"] = True
                forced.append("verifier")

        # 2. Memory: force-on when query has strong historical dependency and temporal records exist
        if (
            analysis.get("historical_dependency", 0.0) >= 0.55
            and context_signals.get("has_temporal_records", 0.0) >= 1.0
            and not routing["memory"]
        ):
            routing["memory"] = True
            forced.append("memory")

        # 3. Guarantee: at least one agent fires
        if not any(routing.values()):
            best = max(scores, key=lambda a: scores[a])
            routing[best] = True
            forced.append(best)

        return {
            "routing": routing,
            "scores": scores,
            "features": features,
            "forced": forced,
        }

    # ------------------------------------------------------------------
    # Online weight update (called after AgentExecutor measures actual delta)
    # ------------------------------------------------------------------

    def update_weights(
        self,
        agent_name: str,
        feature_vec: List[float],
        predicted_mvoi: float,
        actual_delta: float,
        actual_cost: float,
    ) -> None:
        """
        Gradient step:  w_i <- w_i + lr * (actual_delta/cost - predicted_mvoi) * x
        Keeps weights non-negative (clipped at 0) to preserve interpretability.
        """
        if agent_name not in self.weights:
            return

        x = np.array(feature_vec, dtype=float)
        actual_mvoi = actual_delta / max(1.0, actual_cost)
        error = actual_mvoi - predicted_mvoi

        self.weights[agent_name] += _LEARNING_RATE * error * x
        self.weights[agent_name] = np.clip(self.weights[agent_name], 0.0, None)
        self._save_weights()
