import os
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from loguru import logger
from typing import List, Tuple

class FAISSIndex:
    def __init__(self, dim: int, embedding_function=None):
        self.dim = dim
        self.embedding_function = embedding_function
        self.faiss_store = None
        logger.info(f"Initialized LangChain FAISSIndex helper. Dimension: {dim}")

    def build_from_chunks(self, chunks: List, embeddings: np.ndarray):
        """Builds the FAISS vectorstore from chunks and their embeddings using LangChain.
        
        Using distance_strategy='MAX_INNER_PRODUCT' for Cosine Similarity.
        """
        logger.info(f"Building LangChain FAISS index with {len(chunks)} vectors...")
        try:
            texts = [c.text for c in chunks]
            
            # Map chunk IDs and other fields to Document metadata
            metadatas = []
            ids = []
            for c in chunks:
                meta = c.metadata.copy()
                meta["id"] = c.id  # Store ID in metadata for easy extraction
                # Serialize tags list to a comma-separated string to comply with metadata constraints
                if "tags" in meta and isinstance(meta["tags"], list):
                    meta["tags"] = ",".join(meta["tags"])
                metadatas.append(meta)
                ids.append(c.id)

            text_embeddings_pairs = list(zip(texts, embeddings.tolist()))
            
            # Create FAISS index using precomputed embeddings
            self.faiss_store = FAISS.from_embeddings(
                text_embeddings=text_embeddings_pairs,
                embedding=self.embedding_function,
                metadatas=metadatas,
                ids=ids,
                distance_strategy="MAX_INNER_PRODUCT"
            )
            logger.info("LangChain FAISS index built successfully.")
        except Exception as e:
            logger.error(f"Failed to build LangChain FAISS index: {e}")
            raise

    def build(self, embeddings: np.ndarray, ids: List[str]):
        """Build method for compatibility. 
        Note: We prefer build_from_chunks since it passes metadata to FAISS documents,
        but we implement this for signature compliance.
        """
        logger.info("Building FAISS index from raw embeddings list...")
        try:
            texts = [f"Chunk {i}" for i in range(len(ids))]
            metadatas = [{"id": doc_id} for doc_id in ids]
            text_embeddings_pairs = list(zip(texts, embeddings.tolist()))
            
            self.faiss_store = FAISS.from_embeddings(
                text_embeddings=text_embeddings_pairs,
                embedding=self.embedding_function,
                metadatas=metadatas,
                ids=ids,
                distance_strategy="MAX_INNER_PRODUCT"
            )
            logger.info("LangChain FAISS index built successfully via build().")
        except Exception as e:
            logger.error(f"Failed to build FAISS index: {e}")
            raise

    def save(self, index_path: str, ids_path: str = None):
        """Saves the FAISS vectorstore to the index directory."""
        if not self.faiss_store:
            logger.error("Cannot save. FAISS store is not initialized.")
            return

        # LangChain FAISS saves to a directory. We use the directory name of index_path
        folder_path = os.path.dirname(os.path.abspath(index_path))
        logger.info(f"Saving LangChain FAISS index to folder: {folder_path}...")
        try:
            os.makedirs(folder_path, exist_ok=True)
            self.faiss_store.save_local(folder_path)
            logger.info("Successfully saved LangChain FAISS index.")
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")
            raise

    def load(self, index_path: str, ids_path: str = None):
        """Loads the FAISS vectorstore from the index directory."""
        folder_path = os.path.dirname(os.path.abspath(index_path))
        logger.info(f"Loading LangChain FAISS index from folder: {folder_path}...")
        if not os.path.exists(folder_path):
            error_msg = f"FAISS index directory not found at: {folder_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        try:
            self.faiss_store = FAISS.load_local(
                folder_path=folder_path,
                embeddings=self.embedding_function,
                allow_dangerous_deserialization=True
            )
            logger.info("Successfully loaded LangChain FAISS index.")
        except Exception as e:
            logger.error(f"Failed to load FAISS index: {e}")
            raise

    def search(self, query_vec: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        """Searches FAISS by vector query.
        
        Returns a sorted list of (chunk_id, score) tuples.
        """
        if not self.faiss_store:
            logger.warning("Searching an unitialized FAISS index.")
            return []

        # Ensure correct shape
        vec = query_vec[0] if query_vec.ndim > 1 else query_vec
        
        logger.debug(f"Executing LangChain FAISS search for top_k={top_k}...")
        try:
            # Query by vector directly using LangChain FAISS search
            docs_and_scores = self.faiss_store.similarity_search_with_score_by_vector(
                embedding=vec.tolist(),
                k=top_k
            )
            
            results = []
            for doc, score in docs_and_scores:
                # LangChain similarity_search_with_score returns L2 distance or cosine score.
                # Since we configured MAX_INNER_PRODUCT, the score is dot-product similarity.
                chunk_id = doc.metadata.get("id")
                if chunk_id:
                    results.append((str(chunk_id), float(score)))
                    
            logger.debug(f"FAISS search returned {len(results)} matches.")
            return results
        except Exception as e:
            logger.error(f"Error during FAISS search: {e}")
            raise

"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TO SCALE FAISS FOR LARGE DATASETS (> 500k vectors)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
For datasets larger than 500k documents, a flat index (IndexFlatIP) starts 
to slow down because search time scales linearly O(N). To scale to millions 
of documents, we can swap to an inverted file index (IndexIVFFlat), which 
partitions the vector space using k-means clustering.

When using LangChain's FAISS wrapper:
1. Initialize standard FAISS index with clusters:
   import faiss
   quantizer = faiss.IndexFlatIP(dim)
   index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
   
2. Train the index on your vector space:
   index.train(embeddings_subset)
   
3. Build the LangChain FAISS store using this custom index:
   faiss_store = FAISS(
       embedding_function=embeddings,
       index=index,
       docstore=InMemoryDocstore(),
       index_to_docstore_id={}
   )
   faiss_store.add_documents(documents)
"""
