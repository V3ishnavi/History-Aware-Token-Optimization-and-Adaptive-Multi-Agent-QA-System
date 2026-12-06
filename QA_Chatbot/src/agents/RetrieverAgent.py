"""
Retriever Agent — wraps legacy memory / document evidence retrieval.
Returns pruned evidence text and actual tokens used.
"""
from typing import Dict, Any, Tuple


class RetrieverAgent:
    NAME = "retriever"
    PRIOR_COST_TOKENS = 80

    def __init__(self, database, budget_manager):
        self.database = database
        self.budget_manager = budget_manager

    def run(self, conversation_id: int, token_limit: int) -> Tuple[str, int]:
        """
        Fetches legacy memories and prunes to fit within token_limit.
        Returns (evidence_text, tokens_used).
        """
        try:
            legacy = (
                self.database.get_memory(conversation_id=2)
                or self.database.get_memory(conversation_id=conversation_id)
            )
            if not legacy:
                return "", 0
            text, used = self.budget_manager.prune_memories(legacy, max_tokens=token_limit)
            return text or "", used
        except Exception as e:
            print(f"[RetrieverAgent] Error: {e}")
            return "", 0

    def describe(self) -> Dict[str, Any]:
        return {"name": self.NAME, "prior_cost_tokens": self.PRIOR_COST_TOKENS}
