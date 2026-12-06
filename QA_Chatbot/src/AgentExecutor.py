"""
AgentExecutor — runs only the agents selected by AgentRouter,
measures their actual quality contribution, and triggers weight updates.

Quality delta (answer_delta) is approximated by:
  1. Embed the final answer (with this agent's context).
  2. Embed a lightweight "baseline" answer assembled without this agent's output.
  3. cosine_distance = 1 - cosine_similarity → delta proxy.

This avoids a second full LLM call; only the already-loaded embedding model is used.
"""

from __future__ import annotations

import time
from typing import Dict, Any, List, Optional, Tuple

from src.agents.MemoryAgent import MemoryAgent
from src.agents.RetrieverAgent import RetrieverAgent
from src.agents.ReasoningAgent import ReasoningAgent
from src.agents.VerifierAgent import VerifierAgent


class AgentExecutor:
    """
    Orchestrates the execution of selected agents, measures real costs,
    and reports actuals back to AgentRouter for online learning.
    """

    def __init__(
        self,
        memory_agent: MemoryAgent,
        retriever_agent: RetrieverAgent,
        reasoning_agent: ReasoningAgent,
        verifier_agent: VerifierAgent,
        embedding_engine,
        budget_manager,
        agent_router,
        feedback_logger,
    ):
        self.memory_agent    = memory_agent
        self.retriever_agent = retriever_agent
        self.reasoning_agent = reasoning_agent
        self.verifier_agent  = verifier_agent
        self.embedding_engine = embedding_engine
        self.budget_manager   = budget_manager
        self.agent_router     = agent_router
        self.feedback_logger  = feedback_logger

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        routing_result: Dict[str, Any],
        query: str,
        allocations: Dict[str, int],
        conversation_id: int,
        turn_index: int,
    ) -> Dict[str, Any]:
        """
        Executes selected agents, collects outputs, measures quality delta.

        Returns:
            {
              "memory_text":    str,
              "memory_records": list,
              "evidence_text":  str,
              "reasoning_fragment": str,
              "verifier_fragment":  str,
              "execution_log":  list of per-agent dicts,
            }
        """
        routing  = routing_result["routing"]
        scores   = routing_result["scores"]
        features = routing_result["features"]

        output = {
            "memory_text":        "",
            "memory_records":     [],
            "evidence_text":      "",
            "reasoning_fragment": "",
            "verifier_fragment":  "",
            "execution_log":      [],
        }

        # We need a "baseline answer proxy" to estimate delta.
        # We'll compute it lazily as a concatenation of only the query words
        # (represents what LLM would see with NO extra context).
        baseline_emb = self.embedding_engine.encode(query)

        # -- Memory Agent --
        if routing.get("memory", False):
            t0 = time.perf_counter()
            mem_text, mem_records = self.memory_agent.run(
                query=query,
                conversation_id=conversation_id,
                token_limit=allocations.get("document_retrieval", 200),
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            tokens_used = self.budget_manager.count_tokens(mem_text)

            actual_delta = self._measure_delta(baseline_emb, mem_text, query)
            self._update_and_log(
                "memory", features, scores, actual_delta,
                tokens_used, latency_ms, conversation_id, turn_index, routing
            )

            output["memory_text"]    = mem_text
            output["memory_records"] = mem_records
            output["execution_log"].append(self._log_entry("memory", routing, scores, actual_delta, tokens_used, latency_ms))

        # -- Retriever Agent --
        if routing.get("retriever", False):
            t0 = time.perf_counter()
            evid_text, evid_tokens = self.retriever_agent.run(
                conversation_id=conversation_id,
                token_limit=allocations.get("document_retrieval", 200),
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)

            actual_delta = self._measure_delta(baseline_emb, evid_text, query)
            self._update_and_log(
                "retriever", features, scores, actual_delta,
                evid_tokens, latency_ms, conversation_id, turn_index, routing
            )

            # Only use retriever evidence if memory agent didn't already return something
            if not output["memory_text"]:
                output["evidence_text"] = evid_text
            output["execution_log"].append(self._log_entry("retriever", routing, scores, actual_delta, evid_tokens, latency_ms))

        # -- Reasoning Agent --
        if routing.get("reasoning", False):
            t0 = time.perf_counter()
            fragment, frag_tokens = self.reasoning_agent.run(budget=allocations.get("reasoning", 80))
            latency_ms = int((time.perf_counter() - t0) * 1000)

            actual_delta = self._measure_delta(baseline_emb, fragment, query)
            self._update_and_log(
                "reasoning", features, scores, actual_delta,
                frag_tokens, latency_ms, conversation_id, turn_index, routing
            )

            output["reasoning_fragment"] = fragment
            output["execution_log"].append(self._log_entry("reasoning", routing, scores, actual_delta, frag_tokens, latency_ms))

        # -- Verifier Agent --
        if routing.get("verifier", False):
            t0 = time.perf_counter()
            fragment, frag_tokens = self.verifier_agent.run(budget=allocations.get("verification", 50))
            latency_ms = int((time.perf_counter() - t0) * 1000)

            actual_delta = self._measure_delta(baseline_emb, fragment, query)
            self._update_and_log(
                "verifier", features, scores, actual_delta,
                frag_tokens, latency_ms, conversation_id, turn_index, routing
            )

            output["verifier_fragment"] = fragment
            output["execution_log"].append(self._log_entry("verifier", routing, scores, actual_delta, frag_tokens, latency_ms))

        # Log skipped agents too (actual_delta = 0.0 when not activated)
        for agent in ["memory", "retriever", "reasoning", "verifier"]:
            if not routing.get(agent, False):
                self.feedback_logger.log(
                    conversation_id=conversation_id,
                    turn_index=turn_index,
                    agent_name=agent,
                    activated=False,
                    mvoi_score=scores.get(agent, 0.0),
                    predicted_delta=scores.get(agent, 0.0),
                    actual_delta=0.0,
                    tokens_used=0,
                    latency_ms=0,
                )

        return output

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _measure_delta(self, baseline_emb: list, agent_output: str, query: str) -> float:
        """
        Approximates quality contribution of agent output as:
            delta = cosine_similarity(query_emb, combined_emb) -
                    cosine_similarity(query_emb, baseline_emb)
        A higher delta means the agent output moved the context closer to the query intent.
        """
        if not agent_output or not agent_output.strip():
            return 0.0
        try:
            combined_text = query + " " + agent_output[:500]  # limit to avoid cost
            combined_emb  = self.embedding_engine.encode(combined_text)
            query_emb     = self.embedding_engine.encode(query)

            sim_with    = self.embedding_engine.cosine_similarity(query_emb, combined_emb)
            sim_without = self.embedding_engine.cosine_similarity(query_emb, baseline_emb)
            delta = max(0.0, sim_with - sim_without)
            return round(float(delta), 6)
        except Exception:
            return 0.0

    def _update_and_log(
        self,
        agent_name: str,
        features: dict,
        scores: dict,
        actual_delta: float,
        tokens_used: int,
        latency_ms: int,
        conversation_id: int,
        turn_index: int,
        routing: dict,
    ):
        predicted_mvoi = scores.get(agent_name, 0.0)
        feat_vec = features.get(agent_name, [])
        # Online weight update
        self.agent_router.update_weights(
            agent_name=agent_name,
            feature_vec=feat_vec,
            predicted_mvoi=predicted_mvoi,
            actual_delta=actual_delta,
            actual_cost=float(max(1, tokens_used)),
        )
        # Persist to DB
        self.feedback_logger.log(
            conversation_id=conversation_id,
            turn_index=turn_index,
            agent_name=agent_name,
            activated=routing.get(agent_name, False),
            mvoi_score=predicted_mvoi,
            predicted_delta=predicted_mvoi,
            actual_delta=actual_delta,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _log_entry(agent_name, routing, scores, actual_delta, tokens_used, latency_ms):
        return {
            "agent":        agent_name,
            "activated":    routing.get(agent_name, False),
            "mvoi_score":   round(scores.get(agent_name, 0.0), 4),
            "actual_delta": round(actual_delta, 4),
            "tokens_used":  tokens_used,
            "latency_ms":   latency_ms,
        }
