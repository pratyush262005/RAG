import uuid
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from loguru import logger

from qdrant_client import QdrantClient, models as qdrant_models

from rag_faq.ingestion.chunker import FAQChunk


class QdrantVectorStore:
    """Qdrant Cloud vector store that persists FAQ embeddings and performs
    cosine-similarity semantic search.

    Replaces MongoVectorStore for all vector retrieval operations.
    """

    def __init__(self, config):
        self.url = config.QDRANT_URL
        self.api_key = config.QDRANT_API_KEY
        self.collection_name = config.QDRANT_COLLECTION_NAME
        self.embed_dim = config.EMBED_DIM
        self.client: Optional[QdrantClient] = None

        try:
            self.connect()
        except Exception as e:
            logger.warning(
                f"Initial Qdrant connection failed: {e}. "
                "Will reconnect lazily on operations."
            )

    # ------------------------------------------------------------------
    # Connection helpers
    # ------------------------------------------------------------------

    def connect(self):
        """Connect to Qdrant Cloud and ensure the collection exists."""
        if self.client is not None:
            return

        logger.info(f"Connecting to Qdrant Cloud at: {self.url}")
        self.client = QdrantClient(url=self.url, api_key=self.api_key, timeout=30)
        logger.info("Qdrant client created successfully.")
        self._ensure_collection()

    def is_connected(self) -> bool:
        """Returns True if Qdrant is reachable."""
        try:
            if self.client is None:
                self.connect()
            self.client.get_collections()
            return True
        except Exception as e:
            logger.warning(f"Qdrant health check failed: {e}")
            self.client = None
            return False

    def _ensure_collection(self):
        """Creates the Qdrant collection if it does not already exist."""
        if self.client is None:
            return
        try:
            existing = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in existing:
                logger.info(
                    f"Creating Qdrant collection '{self.collection_name}' "
                    f"(dim={self.embed_dim}, distance=Cosine)..."
                )
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=qdrant_models.VectorParams(
                        size=self.embed_dim,
                        distance=qdrant_models.Distance.COSINE,
                    ),
                )
                logger.info(f"Qdrant collection '{self.collection_name}' created.")
            else:
                logger.debug(
                    f"Qdrant collection '{self.collection_name}' already exists."
                )
        except Exception as e:
            logger.error(f"Failed to ensure Qdrant collection: {e}")
            raise

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def upsert(self, chunks: List[FAQChunk], embeddings: np.ndarray):
        """Upsert FAQ chunks together with their embedding vectors into Qdrant.

        Args:
            chunks:     List of FAQChunk objects.
            embeddings: Float32 numpy array of shape (N, embed_dim).
        """
        self.connect()
        if not chunks:
            logger.warning("No chunks to upsert into Qdrant.")
            return

        if embeddings is None or len(embeddings) == 0:
            raise ValueError("Embeddings must be provided for Qdrant upsert.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks/embeddings count mismatch: {len(chunks)} vs {len(embeddings)}"
            )

        logger.info(f"Upserting {len(chunks)} chunks into Qdrant collection '{self.collection_name}'...")

        points = []
        for chunk, vector in zip(chunks, embeddings):
            # Use a deterministic UUID derived from the chunk id so re-ingestion
            # is idempotent (same question → same point id → upsert, not duplicate).
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.id))

            payload = {
                "faq_id": chunk.id,
                "question": chunk.question,
                "answer": chunk.answer,
                "section": chunk.metadata.get("section", ""),
                "source": chunk.metadata.get("source", "manual"),
                "category": chunk.metadata.get("category", "general"),
                "tags": chunk.metadata.get("tags", []),
                "created_at": chunk.metadata.get("created_at", ""),
            }

            points.append(
                qdrant_models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload,
                )
            )

        # Batch upsert — Qdrant supports up to 64 MB per request; chunk if needed
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )
            logger.debug(f"Upserted batch {i // batch_size + 1} ({len(batch)} points).")

        logger.info(f"Qdrant upsert complete. {len(points)} points stored.")

    # ------------------------------------------------------------------
    # Read / search operations
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Semantic cosine-similarity search in Qdrant.

        Args:
            query_vector: 1-D float32 numpy array of shape (embed_dim,).
            top_k:        Number of nearest neighbours to return.

        Returns:
            List of (payload_dict, cosine_score) tuples, best first.
            cosine_score is in [0, 1] — higher means more similar.
        """
        self.connect()
        if query_vector is None or len(query_vector) == 0:
            return []

        logger.info(f"Qdrant semantic search | top_k={top_k}")

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector.tolist(),
                limit=top_k,
                with_payload=True,
            )

            results = []
            for hit in response.points:
                payload = hit.payload or {}
                score = float(hit.score)
                results.append((payload, score))

            logger.info(f"Qdrant search returned {len(results)} results.")
            return results
        except Exception as e:
            logger.error(f"Qdrant search failed: {e}")
            raise

    # ------------------------------------------------------------------
    # Utility operations
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Returns the number of vectors stored in the collection."""
        self.connect()
        try:
            info = self.client.get_collection(self.collection_name)
            return info.points_count or 0
        except Exception as e:
            logger.error(f"Failed to get count from Qdrant: {e}")
            raise

    def delete_all(self):
        """Deletes and recreates the Qdrant collection (full wipe)."""
        self.connect()
        try:
            logger.info(f"Deleting Qdrant collection '{self.collection_name}'...")
            self.client.delete_collection(self.collection_name)
            logger.info("Collection deleted. Recreating...")
            self._ensure_collection()
            logger.info("Qdrant collection wiped and recreated successfully.")
        except Exception as e:
            logger.error(f"Failed to wipe Qdrant collection: {e}")
            raise
