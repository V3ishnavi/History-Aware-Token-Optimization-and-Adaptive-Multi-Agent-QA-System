import json
import re
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
from src.Prompts import TEMPORAL_MEMORY_EXTRACTION_PROMPT
from src.EmbeddingEngine import EmbeddingEngine
from src.Database import Database
from src.LLM import LLM

class MemoryExtractionEngine:
    """
    Extracts structured entities, facts, preferences, temporal anchors,
    and update intents from user conversations.
    """
    def __init__(self, llm: Optional[LLM] = None):
        self.llm = llm

    def extract_facts(self, user_input: str, response: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Extracts structured factual records using the LLM with a rule-based fallback.
        """
        extracted = []
        if self.llm:
            try:
                prompt_messages = [
                    {"role": "system", "content": TEMPORAL_MEMORY_EXTRACTION_PROMPT},
                    {"role": "user", "content": f"User said: {user_input}\nAssistant replied: {response or ''}"}
                ]
                raw_res = self.llm.generate(prompt_messages, max_tokens=400)
                start = raw_res.find("[")
                end = raw_res.rfind("]") + 1
                if start != -1 and end > start:
                    parsed = json.loads(raw_res[start:end])
                    if isinstance(parsed, list):
                        extracted.extend(parsed)
            except Exception as e:
                print(f"[MemoryExtractionEngine] LLM extraction notice: {e}")

        # Safety Heuristic Extraction for key temporal statements (e.g. Budget, Location, Framework)
        if not extracted:
            extracted = self._heuristic_extraction(user_input)

        # Detect temporal anchor from input if not caught by LLM
        months = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
        in_lower = user_input.lower()
        detected_month = next((m.capitalize() for m in months if m in in_lower), None)

        # Clean and validate fields
        valid_facts = []
        for fact in extracted:
            if isinstance(fact, dict) and fact.get("entity") and fact.get("value"):
                anchor = str(fact.get("temporal_anchor", "")).strip()
                if (not anchor or anchor.lower() == "current") and detected_month:
                    anchor = detected_month
                elif not anchor:
                    anchor = "current"

                valid_facts.append({
                    "entity": str(fact.get("entity")).strip(),
                    "attribute": str(fact.get("attribute", "general")).strip(),
                    "value": str(fact.get("value")).strip(),
                    "category": str(fact.get("category", "context")).strip(),
                    "temporal_anchor": anchor,
                    "update_intent": str(fact.get("update_intent", "new")).strip().lower(),
                })
        return valid_facts

    def _heuristic_extraction(self, text: str) -> List[Dict[str, Any]]:
        facts = []
        t_lower = text.lower()

        # Detect Month
        months = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
        anchor = next((m.capitalize() for m in months if m in t_lower), "current")

        # 1. Budget patterns (e.g. "budget is 50,000", "increased budget to 80,000", "budget is now 60,000")
        budget_match = re.search(r"(?:project\s+)?budget\s+(?:is\s+now|now\s+is|increased\s+to|decreased\s+to|updated\s+to|changed\s+to|finally\s+decided\s+on|is|was)\s+((?:inr|rs\.?|₹|\$|€|£)?\s*[\d,]+(?:\s*(?:k|lakh|crore|thousand))?)", t_lower)
        if budget_match:
            val = budget_match.group(1).strip()
            is_update = bool(re.search(r"\b(now|increased|decreased|updated|changed|finally|new)\b", t_lower))

            facts.append({
                "entity": "Project budget",
                "attribute": "amount",
                "value": val,
                "category": "financial constraint",
                "temporal_anchor": anchor,
                "update_intent": "update" if is_update else "new"
            })

        # 2. Tech stack / Framework patterns (e.g. "using PyTorch", "architecture is ResNet", "stack is React")
        tech_match = re.search(r"(?:using|framework\s+is|architecture\s+is|model\s+is)\s+([A-Za-z0-9_\-\.\+]+)", text, re.IGNORECASE)
        if tech_match and "what" not in t_lower:
            facts.append({
                "entity": "Target framework",
                "attribute": "technology",
                "value": tech_match.group(1).strip(),
                "category": "technical constraint",
                "temporal_anchor": anchor,
                "update_intent": "new"
            })

        return facts


class TemporalMemoryManager:
    """
    Manages structured fact matching, contradiction detection, versioning,
    and validity intervals in PostgreSQL.
    """
    def __init__(self, database: Database, embedding_engine: EmbeddingEngine):
        self.db = database
        self.embedder = embedding_engine

    def process_and_store(
        self,
        conversation_id: int,
        extracted_facts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Compares each extracted fact against existing records, detects updates vs contradictions,
        and creates structured versioned entries.
        """
        results = []

        for fact in extracted_facts:
            entity = fact["entity"]
            attribute = fact["attribute"]
            new_value = fact["value"]
            category = fact.get("category", "general")
            update_intent = fact.get("update_intent", "new")
            temporal_anchor = fact.get("temporal_anchor", "current")

            # Generate semantic embedding for the fact
            fact_representation = f"{entity} {attribute}: {new_value} ({temporal_anchor})"
            embedding = self.embedder.encode(fact_representation)

            # Retrieve existing records for the same entity and attribute
            existing_records = self.db.get_temporal_memories_by_entity(
                conversation_id=conversation_id,
                entity=entity,
                attribute=attribute
            )

            if not existing_records:
                # No existing record: create version 1 (status = current)
                note = f"Stated for {temporal_anchor}" if temporal_anchor != "current" else None
                new_id = self.db.save_temporal_memory(
                    conversation_id=conversation_id,
                    entity=entity,
                    attribute=attribute,
                    value=new_value,
                    category=category,
                    status="current",
                    version=1,
                    temporal_anchor=temporal_anchor,
                    valid_from=datetime.now(),
                    valid_to=None,
                    conflict_note=note,
                    embedding=embedding
                )
                results.append({
                    "action": "inserted_v1",
                    "id": new_id,
                    "entity": entity,
                    "value": new_value,
                    "version": 1,
                    "temporal_anchor": temporal_anchor,
                    "status": "current"
                })
            else:
                current_active = next((r for r in existing_records if r["status"] == "current"), None)

                if current_active:
                    # Check for exact duplicate
                    if current_active["value"].strip().lower() == new_value.strip().lower():
                        results.append({
                            "action": "duplicate_skipped",
                            "id": current_active["id"],
                            "entity": entity,
                            "value": new_value,
                            "status": "current"
                        })
                        continue

                    # Value has changed. Determine whether it is an UPDATE or a CONTRADICTION.
                    is_explicit_update = (
                        update_intent in ["update", "assertion"] or
                        temporal_anchor != "current" or
                        bool(re.search(r"\b(now|increased|decreased|updated|changed|finally|decided|new|instead)\b", new_value.lower()))
                    )

                    if is_explicit_update:
                        # 1. Supersede previous active record
                        now_ts = datetime.now()
                        prev_anchor = current_active.get("temporal_anchor") or "earlier period"
                        self.db.update_temporal_memory(
                            record_id=current_active["id"],
                            status="superseded",
                            valid_to=now_ts,
                            conflict_note=f"Stated for {prev_anchor}; superseded by version {current_active['version'] + 1} ({new_value}) in {temporal_anchor}"
                        )

                        # 2. Insert new version with status = 'current'
                        new_version = current_active["version"] + 1
                        new_note = f"Stated for {temporal_anchor}; active version" if temporal_anchor != "current" else None
                        new_id = self.db.save_temporal_memory(
                            conversation_id=conversation_id,
                            entity=entity,
                            attribute=attribute,
                            value=new_value,
                            category=category,
                            status="current",
                            version=new_version,
                            temporal_anchor=temporal_anchor,
                            valid_from=now_ts,
                            valid_to=None,
                            conflict_note=new_note,
                            embedding=embedding
                        )
                        results.append({
                            "action": "superseded_update",
                            "id": new_id,
                            "entity": entity,
                            "previous_value": current_active["value"],
                            "new_value": new_value,
                            "version": new_version,
                            "temporal_anchor": temporal_anchor,
                            "status": "current"
                        })
                    else:
                        # Unresolved contradiction: Retain existing and mark conflict as disputed
                        self.db.update_temporal_memory(
                            record_id=current_active["id"],
                            status="disputed",
                            conflict_note=f"Contradicted by new assertion: '{new_value}'"
                        )
                        new_version = current_active["version"] + 1
                        new_id = self.db.save_temporal_memory(
                            conversation_id=conversation_id,
                            entity=entity,
                            attribute=attribute,
                            value=new_value,
                            category=category,
                            status="disputed",
                            version=new_version,
                            temporal_anchor=temporal_anchor,
                            valid_from=datetime.now(),
                            valid_to=None,
                            conflict_note=f"Contradicts existing record: '{current_active['value']}'",
                            embedding=embedding
                        )
                        results.append({
                            "action": "marked_disputed",
                            "id": new_id,
                            "entity": entity,
                            "value": new_value,
                            "conflicted_with": current_active["value"],
                            "status": "disputed"
                        })
                else:
                    # If all prior versions were superseded or disputed, insert new as current
                    max_ver = max(r["version"] for r in existing_records)
                    new_id = self.db.save_temporal_memory(
                        conversation_id=conversation_id,
                        entity=entity,
                        attribute=attribute,
                        value=new_value,
                        category=category,
                        status="current",
                        version=max_ver + 1,
                        temporal_anchor=temporal_anchor,
                        valid_from=datetime.now(),
                        valid_to=None,
                        conflict_note=f"Stated for {temporal_anchor}",
                        embedding=embedding
                    )
                    results.append({
                        "action": "inserted_next_version",
                        "id": new_id,
                        "entity": entity,
                        "value": new_value,
                        "version": max_ver + 1,
                        "status": "current"
                    })

        return results


class HistoryAwareMemoryRetriever:
    """
    Selects semantically relevant, valid, and up-to-date temporal memory records.
    Differentiates between current facts vs historical point-in-time queries.
    """
    def __init__(self, database: Database, embedding_engine: EmbeddingEngine):
        self.db = database
        self.embedder = embedding_engine

    def retrieve(
        self,
        conversation_id: int,
        query: str,
        token_limit: int = 500
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Retrieves relevant memory facts formatted for the LLM context.
        Respects the allocated evidence token budget.
        """
        all_records = self.db.get_all_temporal_memories(conversation_id=conversation_id)
        if not all_records:
            return "", []

        q_lower = query.lower()
        query_embedding = self.embedder.encode(query)

        # Detect temporal query intent: Is user asking for past / historical records?
        is_historical_query = bool(re.search(
            r"\b(previous|previously|earlier|before|originally|initial|first|history|past|what was|timeline)\b",
            q_lower
        ))
        
        # Check for specific month / temporal reference in user query
        months = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
        target_month = next((m for m in months if m in q_lower), None)

        # Find exact point-in-time historical match if specific timeframe requested
        exact_temporal_match = None
        if target_month:
            # Prioritize direct temporal_anchor match first
            for rec in all_records:
                rec_anchor = (rec.get("temporal_anchor") or "").strip().lower()
                if rec_anchor == target_month:
                    exact_temporal_match = rec
                    break
            # Fallback to conflict_note only if no direct anchor match
            if not exact_temporal_match:
                for rec in all_records:
                    rec_note = (rec.get("conflict_note") or "").lower()
                    if target_month in rec_note:
                        exact_temporal_match = rec
                        break

        # Compute semantic scores
        scored_records = []
        for rec in all_records:
            rec_text = f"{rec['entity']} {rec['attribute']}: {rec['value']} ({rec.get('temporal_anchor') or ''}) ({rec.get('conflict_note') or ''})"
            sim = self.embedder.cosine_similarity(query_embedding, rec.get("embedding", []))
            
            # Entity name overlap boost
            if rec["entity"].lower() in q_lower:
                sim += 0.40

            # Direct temporal match boost
            if target_month and ((rec.get("temporal_anchor") or "").lower() == target_month):
                sim += 0.50

            scored_records.append((sim, rec))

        scored_records.sort(key=lambda x: x[0], reverse=True)

        selected_memories = []
        entities_seen = set()

        for sim, rec in scored_records:
            if sim < 0.20 and rec["entity"].lower() not in q_lower:
                continue

            entity = rec["entity"]
            status = rec["status"]

            if is_historical_query or target_month:
                # Include historical/superseded versions relevant to the query
                selected_memories.append(rec)
            else:
                # Default / Current state queries: prioritize 'current' or 'disputed'
                if status == "current":
                    if entity not in entities_seen:
                        selected_memories.append(rec)
                        entities_seen.add(entity)
                elif status == "disputed":
                    selected_memories.append(rec)
                elif status == "superseded":
                    if "compare" in q_lower or "difference" in q_lower:
                        selected_memories.append(rec)

        if not selected_memories:
            selected_memories = [r for _, r in scored_records if r["status"] == "current"][:3]

        # Format memories with explicit instructions for the LLM
        formatted_sections = []

        # ── Case 1: Specific month asked ─────────────────────────────────────
        if exact_temporal_match and target_month:
            month_cap = target_month.capitalize()
            ver_num  = exact_temporal_match["version"]
            val      = exact_temporal_match["value"]
            entity   = exact_temporal_match["entity"]
            formatted_sections.append(
                f"[HISTORICAL POINT-IN-TIME ANSWER – {month_cap.upper()}]\n"
                f"The user asked specifically about {month_cap}.\n"
                f"Answer ONLY with this fact:\n"
                f"  In {month_cap}, {entity} was {val} (v{ver_num}).\n"
                f"Do NOT mention other versions or ask for clarification."
            )

        # ── Case 2: Generic historical / timeline query (no specific month) ──
        elif is_historical_query and not target_month:
            history_lines = ["[VERSION TIMELINE (oldest → newest)]:"]
            for r in sorted(all_records, key=lambda x: x["version"]):
                anchor_str = f" ({r['temporal_anchor']})" if r.get("temporal_anchor") else ""
                status_str = "CURRENT" if r["status"] == "current" else "superseded"
                history_lines.append(
                    f"  v{r['version']}{anchor_str}: {r['entity']} = {r['value']} [{status_str}]"
                )
            formatted_sections.append("\n".join(history_lines))

        # ── Case 3: Current-state query ───────────────────────────────────────
        else:
            curr_recs = [r for r in selected_memories if r["status"] == "current"]
            if curr_recs:
                curr_lines = ["[CURRENT ACTIVE FACTS – answer from these only]:"]
                for r in curr_recs:
                    anchor_info = (
                        f" (effective since {r['temporal_anchor']})"
                        if r.get("temporal_anchor") and r["temporal_anchor"].lower() != "current"
                        else ""
                    )
                    curr_lines.append(
                        f"  {r['entity']}: {r['value']} [v{r['version']} – CURRENT]{anchor_info}"
                    )
                curr_lines.append(
                    "\nDo NOT use superseded or older versions. The CURRENT row is the final answer."
                )
                formatted_sections.append("\n".join(curr_lines))

            # Also surface disputed facts with a warning
            disputed_recs = [r for r in selected_memories if r["status"] == "disputed"]
            if disputed_recs:
                disp_lines = ["[DISPUTED / UNRESOLVED CONFLICTS]:"]
                for r in disputed_recs:
                    disp_lines.append(
                        f"  {r['entity']}: {r['value']} vs {r.get('conflict_note', '?')} – treat with caution"
                    )
                formatted_sections.append("\n".join(disp_lines))

        memory_text = "\n\n".join(formatted_sections)
        return memory_text, selected_memories
