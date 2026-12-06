from groq import Groq

class LLM:
    def __init__(self, api_key):
        self.client = Groq(api_key=api_key)

    def generate(self, messages, max_tokens: int = None):
        kwargs = {
            "messages": messages,
            "model": "openai/gpt-oss-120b"
        }
        if max_tokens and max_tokens > 0:
            kwargs["max_tokens"] = int(max_tokens)

        chat_completion = self.client.chat.completions.create(**kwargs)
        return chat_completion.choices[0].message.content
