from dataclasses import dataclass
from typing import List, Optional
from loguru import logger


@dataclass
class FAQResult:
    rank: int
    chunk_id: str
    question: str
    answer: str
    score: float
    category: str
    tags: List[str]


class Retriever:
    """Semantic retriever that uses embedding vectors + Qdrant cosine search.

    Replacing keyword-based MongoDB text search with dense vector search means
    that semantically equivalent questions (e.g. "What is VINS?" and
    "Can you tell me about VINS?") produce nearly identical query vectors
    and therefore return the same top-ranked FAQ entries.
    """

    def __init__(self, config, vector_store, embedder):
        self.config = config
        self.vector_store = vector_store
        self.embedder = embedder
        self.default_top_k = config.TOP_K
        logger.info(
            "Retriever initialised with Qdrant semantic search "
            f"(model={config.EMBED_MODEL}, top_k={self.default_top_k})."
        )

    def query(self, user_question: str, top_k: Optional[int] = None) -> List[FAQResult]:
        """Run a semantic search for *user_question*.

        Pipeline:
        1. Embed the user question into a dense vector.
        2. Search Qdrant by cosine similarity.
        3. Return ranked FAQResult list.
        """
        k = top_k if top_k is not None else self.default_top_k
        logger.info(f"Retriever query: '{user_question}' | top_k={k}")

        # 1. Embed the query
        try:
            query_vector = self.embedder.embed_single(user_question)
        except Exception as e:
            logger.error(f"Failed to embed query: {e}")
            raise

        # 2. Semantic search in Qdrant
        try:
            search_results = self.vector_store.search(query_vector, k)
        except Exception as e:
            logger.error(f"Qdrant semantic search failed: {e}")
            raise

        # 3. Assemble FAQResult list
        results: List[FAQResult] = []
        for rank, (doc, score) in enumerate(search_results, 1):
            results.append(
                FAQResult(
                    rank=rank,
                    chunk_id=doc.get("faq_id", f"q_{rank}"),
                    question=doc.get("question", ""),
                    answer=doc.get("answer", ""),
                    score=score,
                    category=doc.get("category", "general"),
                    tags=doc.get("tags", []),
                )
            )

        logger.info(f"Query returned {len(results)} results.")
        if results:
            logger.debug(
                f"Top Result [Rank 1, Score={results[0].score:.4f}]: "
                f"Q: '{results[0].question}' | A: '{results[0].answer[:60]}...'"
            )

        return results
