"""
Memory Agent — wraps HistoryAwareMemoryRetriever.
Returns retrieved temporal memory text and the matching records.
"""
from typing import Dict, Any, Tuple


class MemoryAgent:
    NAME = "memory"

    # Prior cost estimate in tokens (updated via feedback EMA)
    PRIOR_COST_TOKENS = 60

    def __init__(self, memory_retriever):
        self.memory_retriever = memory_retriever

    def run(self, query: str, conversation_id: int, token_limit: int) -> Tuple[str, list]:
        """
        Execute memory retrieval.
        Returns (memory_text, retrieved_records).
        """
        try:
            text, records = self.memory_retriever.retrieve(
                conversation_id=conversation_id,
                query=query,
                token_limit=token_limit
            )
            return text or "", records or []
        except Exception as e:
            print(f"[MemoryAgent] Error: {e}")
            return "", []

    def describe(self) -> Dict[str, Any]:
        return {"name": self.NAME, "prior_cost_tokens": self.PRIOR_COST_TOKENS}
