"""
FeedbackLogger — persists per-query agent execution feedback to PostgreSQL.
Used by AgentRouter to update learned MVOI weights via online gradient descent.
"""
from typing import Dict, Any, List, Optional
import time


class FeedbackLogger:
    """
    Logs actual agent execution outcomes to the agent_feedback table.
    Provides aggregated EMA statistics back to the MVOI estimator.
    """

    EMA_ALPHA = 0.25  # EMA smoothing factor (higher = faster adaptation)

    def __init__(self, database):
        self.database = database

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log(
        self,
        conversation_id: int,
        turn_index: int,
        agent_name: str,
        activated: bool,
        mvoi_score: float,
        predicted_delta: float,
        actual_delta: float,
        tokens_used: int,
        latency_ms: int,
    ) -> None:
        """Persist one agent execution record."""
        try:
            self.database.log_agent_feedback(
                conversation_id=conversation_id,
                turn_index=turn_index,
                agent_name=agent_name,
                activated=activated,
                mvoi_score=mvoi_score,
                predicted_delta=predicted_delta,
                actual_delta=actual_delta,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
            )
        except Exception as e:
            print(f"[FeedbackLogger] Warning: could not persist feedback: {e}")

    # ------------------------------------------------------------------
    # EMA statistics for MVOI weight updates
    # ------------------------------------------------------------------

    def get_ema_stats(self, agent_name: str, conversation_id: int = None) -> Dict[str, float]:
        """
        Returns EMA of actual_delta and tokens_used for the given agent.
        Falls back to prior defaults if no history exists yet.
        """
        PRIORS = {
            "memory":    {"delta": 0.55, "cost": 60.0},
            "retriever": {"delta": 0.35, "cost": 80.0},
            "reasoning": {"delta": 0.50, "cost": 40.0},
            "verifier":  {"delta": 0.30, "cost": 35.0},
        }
        default = PRIORS.get(agent_name, {"delta": 0.40, "cost": 60.0})

        try:
            rows = self.database.get_agent_feedback(agent_name=agent_name, conversation_id=conversation_id)
            if not rows:
                return default

            ema_delta = default["delta"]
            ema_cost  = default["cost"]
            for row in rows:
                ad = row.get("actual_delta", ema_delta)
                tu = row.get("tokens_used", ema_cost)
                ema_delta = self.EMA_ALPHA * ad  + (1 - self.EMA_ALPHA) * ema_delta
                ema_cost  = self.EMA_ALPHA * tu  + (1 - self.EMA_ALPHA) * ema_cost

            return {"delta": round(ema_delta, 4), "cost": round(max(1.0, ema_cost), 2)}
        except Exception as e:
            print(f"[FeedbackLogger] EMA computation error: {e}")
            return default
