"""
Reasoning Agent — injects structured reasoning instructions into the system prompt.
Returns the reasoning prompt fragment and its token cost.
"""
from typing import Dict, Any, Tuple


class ReasoningAgent:
    NAME = "reasoning"
    PRIOR_COST_TOKENS = 40  # just the prompt injection cost

    def __init__(self, reasoning_template: str, budget_manager):
        self.reasoning_template = reasoning_template
        self.budget_manager = budget_manager

    def run(self, budget: int) -> Tuple[str, int]:
        """
        Formats the reasoning prompt fragment for the given token budget.
        Returns (prompt_fragment, tokens_used).
        """
        try:
            fragment = self.reasoning_template.format(budget=budget)
            cost = self.budget_manager.count_tokens(fragment)
            return fragment, cost
        except Exception as e:
            print(f"[ReasoningAgent] Error: {e}")
            return "", 0

    def describe(self) -> Dict[str, Any]:
        return {"name": self.NAME, "prior_cost_tokens": self.PRIOR_COST_TOKENS}
