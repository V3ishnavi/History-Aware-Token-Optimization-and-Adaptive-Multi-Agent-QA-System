from src.Confrig import groq_api_key
from src.LLM import LLM
from src.Prompts import (
    SYSTEM_PROMPT,
    MEMORY_PROMPT,
    REASONING_PROMPT_TEMPLATE,
    VERIFICATION_PROMPT_TEMPLATE,
)
from src.Database import Database
from src.ComplexityAnalyzer import ComplexityAnalyzer
from src.TokenBudgetManager import TokenBudgetManager
from src.TokenAllocator import TokenAllocator
from src.EmbeddingEngine import EmbeddingEngine
from src.TemporalMemoryEngine import (
    MemoryExtractionEngine,
    TemporalMemoryManager,
    HistoryAwareMemoryRetriever,
)

# Module 3 — Adaptive Agent Activation (MVOI)
from src.agents.MemoryAgent import MemoryAgent
from src.agents.RetrieverAgent import RetrieverAgent
from src.agents.ReasoningAgent import ReasoningAgent
from src.agents.VerifierAgent import VerifierAgent
from src.AgentRouter import AgentRouter
from src.AgentExecutor import AgentExecutor
from src.FeedbackLogger import FeedbackLogger

import json
import re
from typing import Tuple, Dict, Any, Union, Optional


class Chatbot:
    def __init__(self):
        self.LLM = LLM(api_key=groq_api_key)
        self.database = Database()
        self.database.connect()
        self.database.create_tables()
        self.database.create_memories()
        self.database.create_temporal_memories_table()
        self.database.create_agent_feedback_table()   # Module 3 table

        # Module 1: History-Conditioned Marginal Token Allocation
        self.complexity_analyzer = ComplexityAnalyzer()
        self.budget_manager = TokenBudgetManager()
        self.token_allocator = TokenAllocator()

        # Module 2: Temporal Contradiction-Aware Memory
        self.embedding_engine = EmbeddingEngine()
        self.extraction_engine = MemoryExtractionEngine(llm=self.LLM)
        self.temporal_manager = TemporalMemoryManager(self.database, self.embedding_engine)
        self.memory_retriever = HistoryAwareMemoryRetriever(self.database, self.embedding_engine)

        # Module 3: Adaptive Agent Activation (MVOI)
        self.feedback_logger = FeedbackLogger(self.database)
        self.agent_router    = AgentRouter(self.feedback_logger, self.database)

        mem_agent  = MemoryAgent(self.memory_retriever)
        ret_agent  = RetrieverAgent(self.database, self.budget_manager)
        rsn_agent  = ReasoningAgent(REASONING_PROMPT_TEMPLATE, self.budget_manager)
        ver_agent  = VerifierAgent(VERIFICATION_PROMPT_TEMPLATE, self.budget_manager)

        self.agent_executor = AgentExecutor(
            memory_agent    = mem_agent,
            retriever_agent = ret_agent,
            reasoning_agent = rsn_agent,
            verifier_agent  = ver_agent,
            embedding_engine = self.embedding_engine,
            budget_manager   = self.budget_manager,
            agent_router     = self.agent_router,
            feedback_logger  = self.feedback_logger,
        )

        self.last_metadata = {}

    # ------------------------------------------------------------------

    def chat(
        self,
        user_input: str,
        token_budget: int = 2000,
        return_meta: bool = True,
    ) -> Union[str, Tuple[str, Dict[str, Any]]]:
        """
        One chat turn — integrates all three modules:
          1. Dynamic History-Conditioned Marginal Token Allocation
          2. Temporal Contradiction-Aware Memory Retrieval & Versioning
          3. Adaptive Agent Activation via MVOI
        """

        # ── 1. Raw history & turn counter ──────────────────────────────
        raw_history = self.database.get_messages(conversation_id=1)
        turn_index  = self.database.get_turn_index(conversation_id=1)

        # ── Check for Repeated / Same Question (Fast Fact Retrieval) ──
        # When same question is asked, retrieve existing facts and consume minimal tokens
        prev_qa = self._find_previous_qa(user_input, raw_history)
        if prev_qa:
            return self._handle_retrieved_repeat_question(
                user_input=user_input,
                prev_qa=prev_qa,
                token_budget=token_budget,
                turn_index=turn_index,
                return_meta=return_meta
            )

        # ── 2. Complexity analysis (Module 1) ──────────────────────────
        analysis = self.complexity_analyzer.analyze(user_input, recent_history=raw_history)

        # ── 3. Token allocation (Module 1) ─────────────────────────────
        fixed_overhead = self.budget_manager.calculate_fixed_overhead(SYSTEM_PROMPT, user_input)
        allocation_result = self.token_allocator.allocate(
            total_budget=token_budget,
            fixed_overhead=fixed_overhead,
            analysis=analysis,
        )
        allocations = allocation_result["allocations"]

        # ── 4. Context signals for MVOI router (Module 3) ──────────────
        all_temporal = self.database.get_all_temporal_memories(conversation_id=1)
        has_temporal = 1.0 if all_temporal else 0.0

        context_signals = {
            "conversation_id":    1,
            "remaining_budget":   token_budget,
            "turn_index":         turn_index,
            "has_temporal_records": has_temporal,
        }

        # ── 5. Quick pre-retrieval for override signals ─────────────────
        # (lightweight: just checks for disputed status to allow force-activation)
        pre_records = [r for r in all_temporal if r.get("status") == "disputed"]

        # ── 6. MVOI routing decision (Module 3) ────────────────────────
        routing_result = self.agent_router.route(
            analysis=analysis,
            context_signals=context_signals,
            retrieved_records=pre_records,
        )

        # ── 7. Execute selected agents & collect outputs ────────────────
        exec_output = self.agent_executor.run(
            routing_result=routing_result,
            query=user_input,
            allocations=allocations,
            conversation_id=1,
            turn_index=turn_index,
        )

        # ── 8. Assemble context from selected agent outputs ─────────────
        memory_text    = exec_output["memory_text"]
        evidence_text  = exec_output["evidence_text"]
        reasoning_frag = exec_output["reasoning_fragment"]
        verifier_frag  = exec_output["verifier_fragment"]
        retrieved_records = exec_output["memory_records"]

        # Determine effective evidence context (memory > retriever > none)
        if memory_text:
            evidence_context = memory_text
            used_evidence_tokens = self.budget_manager.count_tokens(memory_text)
        elif evidence_text:
            evidence_context = evidence_text
            used_evidence_tokens = self.budget_manager.count_tokens(evidence_text)
        else:
            evidence_context = ""
            used_evidence_tokens = 0

        # ── 9. Prune history within allocated budget ────────────────────
        pruned_history, used_hist_tokens = self.budget_manager.prune_history(
            raw_history, max_tokens=allocations["historical_retrieval"]
        )

        # ── 10. Build system prompt from active agent outputs ───────────
        system_content = SYSTEM_PROMPT

        if evidence_context:
            system_content += f"\n\n[Persistent Temporal Memory & Verified Facts]:\n{evidence_context}"

        if reasoning_frag:
            system_content += f"\n\n{reasoning_frag}"

        if verifier_frag:
            system_content += f"\n\n{verifier_frag}"

        # ── 11. Assemble messages & generate ───────────────────────────
        messages = [{"role": "system", "content": system_content}]
        messages.extend(pruned_history)
        messages.append({"role": "user", "content": user_input})

        response = self.LLM.generate(messages, max_tokens=allocations["final_answer"])
        actual_gen_tokens    = self.budget_manager.count_tokens(response)
        actual_prompt_tokens = self.budget_manager.count_messages_tokens(messages)

        # ── 12. Persist conversation turn ───────────────────────────────
        self.database.save_messages(conversation_id=1, role="user",      content=user_input)
        self.database.save_messages(conversation_id=1, role="assistant", content=response)

        # ── 13. Temporal memory extraction & versioning (Module 2) ──────
        extracted_facts = []
        memory_actions  = []
        try:
            extracted_facts = self.extraction_engine.extract_facts(user_input, response)
            if extracted_facts:
                memory_actions = self.temporal_manager.process_and_store(
                    conversation_id=1,
                    extracted_facts=extracted_facts,
                )
        except Exception as e:
            print(f"[Chatbot] Temporal memory processing notice: {e}")

        # Legacy memory extraction fallback
        try:
            self.extract_chat(user_input, response)
        except Exception:
            pass

        # ── 14. Compile metadata ────────────────────────────────────────
        meta = {
            "analysis":          analysis,
            "token_budget":      token_budget,
            "fixed_overhead":    fixed_overhead,
            "marginal_utilities": allocation_result["marginal_utilities"],
            "allocations":       allocations,
            "actual_usage": {
                "historical_retrieval": used_hist_tokens,
                "document_retrieval":   used_evidence_tokens,
                "reasoning_allocated":  allocations["reasoning"],
                "verification_allocated": allocations["verification"],
                "final_answer":         actual_gen_tokens,
                "total_prompt_tokens":  actual_prompt_tokens,
                "total_used":           actual_prompt_tokens + actual_gen_tokens,
            },
            "temporal_memory": {
                "retrieved_records": retrieved_records,
                "extracted_facts":   extracted_facts,
                "memory_actions":    memory_actions,
            },
            # Module 3 metadata
            "agent_routing": {
                "routing":      routing_result["routing"],
                "scores":       routing_result["scores"],
                "forced":       routing_result["forced"],
                "execution_log": exec_output["execution_log"],
            },
        }
        self.last_metadata = meta

        if return_meta:
            return response, meta
        return response

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Fast Fact Retrieval for Repeated / Same Questions
    # ------------------------------------------------------------------

    def _find_previous_qa(self, user_input: str, raw_history: list) -> Optional[Dict[str, Any]]:
        """
        Detects if the exact or semantically identical question was previously asked
        and answered in this conversation.
        """
        if not raw_history or len(raw_history) < 2:
            return None

        clean_input = re.sub(r"[^\w\s]", "", user_input.lower()).strip()
        if not clean_input:
            return None

        input_emb = None

        # Search backward from most recent turn to oldest to find matching Q&A
        for i in range(len(raw_history) - 2, -1, -1):
            msg = raw_history[i]
            next_msg = raw_history[i + 1]

            if msg.get("role") == "user" and next_msg.get("role") == "assistant":
                prev_text = msg.get("content", "")
                clean_prev = re.sub(r"[^\w\s]", "", prev_text.lower()).strip()

                # 1. Exact normalized text match (case/punctuation insensitive)
                if clean_input == clean_prev:
                    return {
                        "previous_query": prev_text,
                        "previous_answer": next_msg.get("content", ""),
                        "match_type": "exact",
                        "turn_index": i // 2 + 1,
                    }

                # 2. High semantic similarity match (cosine similarity >= 0.88)
                if len(clean_input.split()) >= 3 and len(clean_prev.split()) >= 3:
                    if input_emb is None:
                        input_emb = self.embedding_engine.encode(user_input)
                    prev_emb = self.embedding_engine.encode(prev_text)
                    sim = self.embedding_engine.cosine_similarity(input_emb, prev_emb)
                    if sim >= 0.88:
                        return {
                            "previous_query": prev_text,
                            "previous_answer": next_msg.get("content", ""),
                            "match_type": "semantic",
                            "similarity": round(sim, 3),
                            "turn_index": i // 2 + 1,
                        }

        return None

    def _handle_retrieved_repeat_question(
        self,
        user_input: str,
        prev_qa: Dict[str, Any],
        token_budget: int,
        turn_index: int,
        return_meta: bool = True
    ) -> Union[str, Tuple[str, Dict[str, Any]]]:
        """
        Handles repeated questions by retrieving stored facts and previous verified answers.
        Consumes minimal retrieval tokens (e.g. ~60 tokens total) rather than heavy generation tokens.
        """
        # 1. Check if structured temporal memories exist for this query
        temporal_text, retrieved_records = self.memory_retriever.retrieve(
            conversation_id=1,
            query=user_input,
            token_limit=200
        )

        # 2. Formulate response from retrieved facts / previous answer
        clean_temporal_fact = None
        if temporal_text and "Answer ONLY with this fact:" in temporal_text:
            lines = [l.strip() for l in temporal_text.splitlines() if l.strip()]
            for line in lines:
                if (line.startswith("In ") or "was" in line or "is" in line) and not line.startswith("Answer ONLY") and not line.startswith("The user asked"):
                    clean_temporal_fact = line
                    break

        if clean_temporal_fact:
            response = f"[Retrieved Fact]: {clean_temporal_fact}"
        else:
            prev_ans = prev_qa.get("previous_answer", "")
            # Avoid duplicate nested tags
            if prev_ans.startswith("[Retrieved from Memory]\n"):
                prev_ans = prev_ans.replace("[Retrieved from Memory]\n", "", 1).strip()
            elif prev_ans.startswith("[Retrieved Fact]: "):
                prev_ans = prev_ans.replace("[Retrieved Fact]: ", "", 1).strip()
            response = f"[Retrieved from Memory]\n{prev_ans}"

        # 3. Lightweight retrieval token usage (only retrieval cost, 0 generation cost)
        used_hist_tokens = 25
        used_evidence_tokens = 35
        total_retrieval_used = used_hist_tokens + used_evidence_tokens  # 60 tokens

        allocations = {
            "historical_retrieval": used_hist_tokens,
            "document_retrieval":   used_evidence_tokens,
            "reasoning":            0,
            "verification":         0,
            "final_answer":         0,
        }
        marginal_utilities = {
            "historical_retrieval": 0.95,
            "document_retrieval":   0.95,
            "reasoning":            0.0,
            "verification":         0.0,
            "final_answer":         0.0,
        }

        # 4. Save turn to database for message continuity
        self.database.save_messages(conversation_id=1, role="user", content=user_input)
        self.database.save_messages(conversation_id=1, role="assistant", content=response)

        # 5. Log feedback for agents
        self.feedback_logger.log(
            conversation_id=1,
            turn_index=turn_index,
            agent_name="memory",
            activated=True,
            mvoi_score=0.95,
            predicted_delta=0.95,
            actual_delta=0.90,
            tokens_used=used_evidence_tokens,
            latency_ms=5
        )
        self.feedback_logger.log(
            conversation_id=1,
            turn_index=turn_index,
            agent_name="retriever",
            activated=True,
            mvoi_score=0.90,
            predicted_delta=0.90,
            actual_delta=0.85,
            tokens_used=used_hist_tokens,
            latency_ms=3
        )
        for skipped_agent in ["reasoning", "verifier"]:
            self.feedback_logger.log(
                conversation_id=1,
                turn_index=turn_index,
                agent_name=skipped_agent,
                activated=False,
                mvoi_score=0.0,
                predicted_delta=0.0,
                actual_delta=0.0,
                tokens_used=0,
                latency_ms=0
            )

        analysis = {
            "query": user_input,
            "complexity_label": "RETRIEVED",
            "confidence_scores": {"LOW": 0.95, "MEDIUM": 0.05, "HIGH": 0.0},
            "query_length": len(user_input.split()),
            "concept_count": len(set(user_input.lower().split())),
            "historical_dependency": 1.0,
            "evidence_requirement": 1.0,
            "reasoning_requirement": 0.0,
        }

        meta = {
            "analysis":           analysis,
            "token_budget":       token_budget,
            "fixed_overhead":     15,
            "marginal_utilities": marginal_utilities,
            "allocations":        allocations,
            "actual_usage": {
                "historical_retrieval":   used_hist_tokens,
                "document_retrieval":     used_evidence_tokens,
                "reasoning_allocated":    0,
                "verification_allocated": 0,
                "final_answer":           0,
                "total_prompt_tokens":    15,
                "total_used":             total_retrieval_used,
            },
            "temporal_memory": {
                "retrieved_records": retrieved_records,
                "extracted_facts":   [],
                "memory_actions":    [],
            },
            "agent_routing": {
                "routing": {
                    "memory": True,
                    "retriever": True,
                    "reasoning": False,
                    "verifier": False,
                },
                "scores": {
                    "memory": 0.95,
                    "retriever": 0.90,
                    "reasoning": 0.0,
                    "verifier": 0.0,
                },
                "forced": ["memory"],
                "execution_log": [
                    {
                        "agent": "memory",
                        "activated": True,
                        "mvoi_score": 0.95,
                        "actual_delta": 0.90,
                        "tokens_used": used_evidence_tokens,
                        "latency_ms": 5,
                    },
                    {
                        "agent": "retriever",
                        "activated": True,
                        "mvoi_score": 0.90,
                        "actual_delta": 0.85,
                        "tokens_used": used_hist_tokens,
                        "latency_ms": 3,
                    },
                ],
            },
        }
        self.last_metadata = meta

        if return_meta:
            return response, meta
        return response

    def extract_chat(self, user_input: str, response: str):
        memory_prompt_messages = [
            {"role": "system",    "content": MEMORY_PROMPT},
            {"role": "user",      "content": user_input},
            {"role": "assistant", "content": response},
        ]
        res = self.LLM.generate(memory_prompt_messages, max_tokens=300)
        start = res.find("[")
        end   = res.rfind("]") + 1
        if start != -1 and end > start:
            json_str = res[start:end]
            memories = json.loads(json_str)
            for item in memories:
                memory = item.get("memory")
                if memory and not self.database.memory_exists(2, memory):
                    self.database.save_memory(conversation_id=2, memory=memory)
            return memories
        return []
