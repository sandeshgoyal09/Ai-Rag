import google.generativeai as genai
from config import Config

# Configure GenAI with the API key from config
genai.configure(api_key=Config.GOOGLE_API_KEY)

def get_single_embedding(text: str) -> list[float]:
    """
    Get embedding for a single string using Gemini.
    """
    if not text or not text.strip():
        raise ValueError("Empty text passed for embedding")

    res = genai.embed_content(
        model=Config.EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_document"
    )

    return res["embedding"]

def get_bulk_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Get embeddings for a list of strings.
    """
    if not texts:
        return []

    res = genai.embed_content(
        model=Config.EMBEDDING_MODEL,
        content=texts,
        task_type="retrieval_document"
    )

    return [r["embedding"] for r in res]
