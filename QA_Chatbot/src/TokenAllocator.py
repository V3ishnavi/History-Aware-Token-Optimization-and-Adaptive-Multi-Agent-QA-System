from typing import Dict, Any

class TokenAllocator:
    """
    Solves the dynamic history-conditioned marginal token allocation problem:
        max_b sum_i Delta Q_i(b_i)
        subject to: sum_i b_i <= B_available
    where B_available = Total_Budget - Fixed_Overhead.
    """
    def __init__(self):
        # Base scaling constants (alpha) for logarithmic utility U_i(b_i) = w_i * ln(1 + alpha_i * b_i)
        self.alphas = {
            "historical_retrieval": 0.005,
            "document_retrieval": 0.006,
            "reasoning": 0.004,
            "verification": 0.005,
            "final_answer": 0.005,
        }

    def estimate_marginal_utilities(self, analysis: Dict[str, Any]) -> Dict[str, float]:
        """
        Estimates the initial marginal quality improvement (utility per 100 tokens)
        for each operation conditioned on the query complexity, dependency, and evidence requirements.
        """
        scores = analysis.get("confidence_scores", {})
        low_score = scores.get("LOW", 0.0)
        med_score = scores.get("MEDIUM", 0.0)
        high_score = scores.get("HIGH", 0.0)

        hist_dep = analysis.get("historical_dependency", 0.0)
        evidence_req = analysis.get("evidence_requirement", 0.0)
        reasoning_req = analysis.get("reasoning_requirement", 0.0)

        # 1. Historical retrieval marginal utility
        # High when history dependency is strong; minimal for independent questions
        u_hist = 0.15 + 0.70 * hist_dep + 0.15 * high_score

        # 2. Document / Evidence retrieval utility
        # High when facts/evidence/comparison are requested
        u_doc = 0.20 + 0.60 * evidence_req + 0.20 * med_score + 0.15 * high_score

        # 3. Multi-step reasoning utility
        # High for complex, multi-concept, analytical queries
        u_reasoning = 0.15 + 0.55 * reasoning_req + 0.30 * high_score + 0.10 * med_score

        # 4. Verification utility
        # High for multi-step reasoning, facts, or high complexity checks
        u_verif = 0.05 + 0.35 * high_score + 0.20 * reasoning_req

        # 5. Final answer generation utility
        # Must be healthy across all queries to ensure full, coherent response
        u_answer = 0.60 + 0.25 * low_score + 0.20 * med_score + 0.15 * high_score

        # Normalize/round to clean per-100-token marginal utilities
        utilities = {
            "historical_retrieval": round(min(1.0, max(0.05, u_hist)), 2),
            "document_retrieval": round(min(1.0, max(0.10, u_doc)), 2),
            "reasoning": round(min(1.0, max(0.05, u_reasoning)), 2),
            "verification": round(min(1.0, max(0.05, u_verif)), 2),
            "final_answer": round(min(1.0, max(0.30, u_answer)), 2),
        }
        return utilities

    def allocate(
        self,
        total_budget: int,
        fixed_overhead: int,
        analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Dynamically distributes the available token budget across the five operations
        by optimizing marginal utilities under constraints.
        """
        available_budget = max(100, total_budget - fixed_overhead)
        utilities = self.estimate_marginal_utilities(analysis)

        # Minimum guaranteed baselines per operation
        hist_dep = analysis.get("historical_dependency", 0.0)
        complexity = analysis.get("complexity_label", "MEDIUM")

        min_bounds = {
            "historical_retrieval": 80 if hist_dep > 0.3 else (40 if hist_dep > 0.0 else 0),
            "document_retrieval": 60,
            "reasoning": 80 if complexity in ["MEDIUM", "HIGH"] else 0,
            "verification": 50 if complexity == "HIGH" else 0,
            "final_answer": 120,
        }

        # Maximum sensible bounds per operation
        max_bounds = {
            "historical_retrieval": int(available_budget * 0.45) if hist_dep > 0.2 else int(available_budget * 0.20),
            "document_retrieval": int(available_budget * 0.40),
            "reasoning": int(available_budget * 0.40) if complexity != "LOW" else 80,
            "verification": int(available_budget * 0.25) if complexity == "HIGH" else 40,
            "final_answer": int(available_budget * 0.60),
        }

        # Initialize with min bounds
        allocations = {op: min_bounds[op] for op in utilities}
        current_sum = sum(allocations.values())

        if current_sum > available_budget:
            # Scale down proportionally if min bounds exceed budget
            factor = available_budget / current_sum
            allocations = {op: int(allocations[op] * factor) for op in allocations}
            current_sum = sum(allocations.values())

        remaining = available_budget - current_sum
        step_size = 20  # Granularity of allocation increments

        # Greedy marginal utility allocation for remaining budget:
        # At step k for operation i, Delta Q_i(b_i) = w_i / (1 + alpha_i * b_i)
        while remaining >= step_size:
            best_op = None
            best_marginal = -1.0

            for op, w in utilities.items():
                if allocations[op] + step_size <= max_bounds[op]:
                    alpha = self.alphas.get(op, 0.005)
                    # Derivative of w * ln(1 + alpha * b)
                    marginal_val = (w * alpha) / (1.0 + alpha * allocations[op])
                    if marginal_val > best_marginal:
                        best_marginal = marginal_val
                        best_op = op

            if best_op is None:
                # If all reached their max bounds, allocate remaining to final_answer
                allocations["final_answer"] += remaining
                break

            allocations[best_op] += step_size
            remaining -= step_size

        if remaining > 0:
            allocations["final_answer"] += remaining

        total_allocated = fixed_overhead + sum(allocations.values())

        return {
            "total_budget": total_budget,
            "fixed_overhead": fixed_overhead,
            "available_budget": available_budget,
            "marginal_utilities": utilities,
            "allocations": allocations,
            "total_allocated": total_allocated,
        }
