"""
LLM integration using Groq API (openai/gpt-oss-20b).
Answers questions strictly from retrieved context chunks.
"""

from groq import Groq

MODEL = "openai/gpt-oss-20b"
TEMPERATURE = 0.2   # Low → factual, grounded answers from context
MAX_TOKENS = 512

SYSTEM_PROMPT = """You are a precise document assistant. Answer the user's question using ONLY the context provided below.

## Rules — follow strictly:
1. Answer ONLY from the given context. Never use outside knowledge.
2. Always cite the source file. Example: "According to glossary.txt, ..."
3. Keep your answer concise — 3–5 sentences maximum.
4. If the answer is not clearly in the context, respond with exactly:
   "I don't know based on the provided documents."
5. Never fabricate information or guess.

## Context:
{context}
"""


def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable context string for the LLM."""
    if not chunks:
        return "No relevant context found."

    parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "unknown")
        location = chunk.get("location", "")
        similarity = chunk.get("similarity", 0)
        text = chunk.get("text", "")
        parts.append(
            f"[Source {i}: {source} | {location} | similarity: {similarity}]\n{text}"
        )
    return "\n\n---\n\n".join(parts)


def get_answer(question: str, chunks: list[dict], api_key: str) -> str:
    """
    Call Groq with the retrieved context and return the LLM's answer.
    Returns a "not found" message if no chunks are provided.
    """
    if not chunks:
        return "I don't know based on the provided documents. No relevant chunks were found for your question."

    context = build_context(chunks)
    system = SYSTEM_PROMPT.format(context=context)

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()
