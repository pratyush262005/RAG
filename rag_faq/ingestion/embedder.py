import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings
from loguru import logger
from typing import List

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        logger.info(f"Initializing LangChain HuggingFaceEmbeddings with model: {model_name}")
        try:
            model_kwargs = {'device': 'cpu'}
            encode_kwargs = {'normalize_embeddings': True}  # Ensures L2 normalization
            
            self.model = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs=model_kwargs,
                encode_kwargs=encode_kwargs
            )
            logger.info("LangChain HuggingFaceEmbeddings initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to load LangChain HuggingFaceEmbeddings '{model_name}': {e}")
            raise

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encodes a list of texts into a float32 L2-normalized 2D numpy array of shape (N, D)."""
        if not texts:
            logger.warning("Empty text list passed to encode(). Returning empty array.")
            return np.empty((0, 0), dtype=np.float32)
        
        logger.debug(f"Encoding {len(texts)} texts via LangChain...")
        try:
            embeddings = self.model.embed_documents(texts)
            embeddings_clean = np.array(embeddings, dtype=np.float32)
            logger.debug(f"Generated embeddings shape: {embeddings_clean.shape}")
            return embeddings_clean
        except Exception as e:
            logger.error(f"Error during batch encoding: {e}")
            raise

    def embed_single(self, text: str) -> np.ndarray:
        """Encodes a single text into a float32 L2-normalized 1D numpy array of shape (D,)."""
        logger.debug(f"Encoding single text via LangChain...")
        try:
            embedding = self.model.embed_query(text)
            embedding_clean = np.array(embedding, dtype=np.float32)
            logger.debug(f"Generated single embedding shape: {embedding_clean.shape}")
            return embedding_clean
        except Exception as e:
            logger.error(f"Error during single text encoding: {e}")
            raise
