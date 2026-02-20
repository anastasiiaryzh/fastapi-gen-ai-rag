from app.domain.interfaces.llm import LLMRepository


class LLMClient(LLMRepository):
    def __init__(self, client, gpt_deployment: str, embedding_deployment: str):
        self.client = client
        self.gpt_deployment = gpt_deployment
        self.embedding_deployment = embedding_deployment

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.embedding_deployment,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def generate(self, system_prompt: str, context: str, question: str) -> str:
        """Simple single-turn generation (no tool calling)."""
        response = self.client.chat.completions.create(
            model=self.gpt_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        content = response.choices[0].message.content
        if content is None:
            raise ValueError(
                "LLM returned no text content; response may have been filtered"
            )
        return content
