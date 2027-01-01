"""Step 5: turn text into vectors with a local Hugging Face model (no API key, no cost)."""

from functools import cache

from support_rag.config import settings

# bge-v1.5 works best when *queries* carry this prefix; documents are embedded as-is.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@cache
def model():
    from sentence_transformers import SentenceTransformer  # slow import: only when we actually embed

    m = SentenceTransformer(settings.embedding_model, device="cpu")
    dim = m.get_embedding_dimension()
    assert dim == settings.embedding_dim, f"{settings.embedding_model} makes {dim}-dim vectors, EMBEDDING_DIM is {settings.embedding_dim}"
    return m


def embed_documents(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    # normalize => vectors have length 1, so cosine similarity is a plain dot product
    vecs = model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 100)
    return vecs.tolist()


def embed_query(query: str) -> list[float]:
    return model().encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
