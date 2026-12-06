"""
Verifier Agent — injects verification guidelines into the system prompt.
Returns the verification prompt fragment and its token cost.
"""
from typing import Dict, Any, Tuple


class VerifierAgent:
    NAME = "verifier"
    PRIOR_COST_TOKENS = 35

    def __init__(self, verification_template: str, budget_manager):
        self.verification_template = verification_template
        self.budget_manager = budget_manager

    def run(self, budget: int) -> Tuple[str, int]:
        """
        Formats the verification prompt fragment.
        Returns (prompt_fragment, tokens_used).
        """
        try:
            fragment = self.verification_template.format(budget=budget)
            cost = self.budget_manager.count_tokens(fragment)
            return fragment, cost
        except Exception as e:
            print(f"[VerifierAgent] Error: {e}")
            return "", 0

    def describe(self) -> Dict[str, Any]:
        return {"name": self.NAME, "prior_cost_tokens": self.PRIOR_COST_TOKENS}
