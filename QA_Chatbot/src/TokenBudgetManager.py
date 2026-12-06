from typing import List, Dict, Any, Tuple
import tiktoken

class TokenBudgetManager:
    """
    Manages token counting, fixed overhead calculation, and history/evidence pruning
    to strictly adhere to allocated token budgets.
    """
    def __init__(self, encoding_name: str = "cl100k_base"):
        try:
            self.encoder = tiktoken.get_encoding(encoding_name)
        except Exception:
            try:
                self.encoder = tiktoken.encoding_for_model("gpt-4o")
            except Exception:
                self.encoder = None

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self.encoder:
            return len(self.encoder.encode(text))
        # Conservative heuristic fallback: ~3.5 chars per token
        return max(1, int(len(text) / 3.5))

    def count_message_overhead(self, role: str, content: str) -> int:
        # Standard chat completion structure overhead (~4 tokens per message)
        return self.count_tokens(content) + 4

    def count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        """
        Calculates total tokens across all messages including chat format overhead.
        """
        if not messages:
            return 0
        total = 0
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            total += self.count_message_overhead(role, content)
        total += 3  # Assistant reply priming
        return total

    def calculate_fixed_overhead(self, system_prompt: str, user_query: str) -> int:
        """
        Calculates the mandatory tokens required by the base system instructions
        and the user's latest query before history/evidence is injected.
        """
        sys_tokens = self.count_message_overhead("system", system_prompt)
        user_tokens = self.count_message_overhead("user", user_query)
        base_priming = 3  # Assistant reply priming
        return sys_tokens + user_tokens + base_priming

    def prune_history(self, history: List[Dict[str, str]], max_tokens: int) -> Tuple[List[Dict[str, str]], int]:
        """
        Selects the most recent conversation messages fitting within max_tokens.
        Preserves chronological ordering.
        Returns: (pruned_messages, actual_tokens_used)
        """
        if not history or max_tokens <= 0:
            return [], 0

        selected = []
        accumulated_tokens = 0

        # Traverse backwards from latest message to preserve recent context
        for msg in reversed(history):
            content = msg.get("content", "")
            role = msg.get("role", "user")
            cost = self.count_message_overhead(role, content)

            if accumulated_tokens + cost <= max_tokens:
                selected.append(msg)
                accumulated_tokens += cost
            else:
                break

        selected.reverse()
        return selected, accumulated_tokens

    def prune_memories(self, memories: List[Dict[str, Any]], max_tokens: int) -> Tuple[str, int]:
        """
        Selects user memories/evidence items fitting within max_tokens.
        Returns: (formatted_evidence_text, actual_tokens_used)
        """
        if not memories or max_tokens <= 0:
            return "", 0

        formatted_lines = []
        accumulated_tokens = 0

        for item in memories:
            mem_text = item.get("memory", "") if isinstance(item, dict) else str(item)
            line = f"- {mem_text.strip()}\n"
            cost = self.count_tokens(line)

            if accumulated_tokens + cost <= max_tokens:
                formatted_lines.append(line)
                accumulated_tokens += cost
            else:
                break

        result_text = "".join(formatted_lines)
        return result_text, accumulated_tokens
