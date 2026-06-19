from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from loguru import logger
from typing import List
import numpy as np

from rag_faq.ingestion.chunker import FAQChunk

class ChromaStore:
    def __init__(self, config, embedding_function):
        self.persist_dir = config.CHROMA_PERSIST_DIR
        self.collection_name = "faq_collection"
        self.embedding_function = embedding_function
        
        logger.info(f"Initializing LangChain Chroma vectorstore at: {self.persist_dir}")
        try:
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=self.persist_dir
            )
            logger.info("LangChain Chroma vectorstore initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize LangChain Chroma: {e}")
            raise

    def upsert(self, chunks: List[FAQChunk], embeddings: np.ndarray = None):
        """Upserts FAQChunks into ChromaDB.
        
        We convert FAQChunks to LangChain Document objects.
        """
        if not chunks:
            logger.warning("No chunks to upsert into ChromaStore.")
            return

        logger.info(f"Upserting {len(chunks)} documents into LangChain Chroma...")
        try:
            documents = []
            ids = []
            for c in chunks:
                meta = c.metadata.copy()
                # Serialize tags list to a comma-separated string to comply with ChromaDB metadata rules
                if "tags" in meta and isinstance(meta["tags"], list):
                    meta["tags"] = ",".join(meta["tags"])
                
                doc = Document(
                    page_content=c.text,
                    metadata=meta
                )
                documents.append(doc)
                ids.append(c.id)

            # Chroma client adds documents and batch encodes them
            self.vectorstore.add_documents(documents, ids=ids)
            logger.info("ChromaStore upsert completed successfully.")
        except Exception as e:
            logger.error(f"Error during ChromaDB upsert: {e}")
            raise

    def get_by_ids(self, ids: List[str]) -> List[dict]:
        """Returns documents + metadata matching the list of ids."""
        if not ids:
            return []

        logger.debug(f"Fetching {len(ids)} documents from ChromaStore by IDs...")
        try:
            results = self.vectorstore.get(ids=ids)
            
            ret_docs = []
            if results and "ids" in results:
                for idx in range(len(results["ids"])):
                    doc_id = results["ids"][idx]
                    doc_text = results["documents"][idx] if results["documents"] else ""
                    doc_meta = results["metadatas"][idx] if results["metadatas"] else {}
                    
                    # Deserialize tags back to list of strings
                    if doc_meta and "tags" in doc_meta and isinstance(doc_meta["tags"], str):
                        tags_str = doc_meta["tags"]
                        doc_meta["tags"] = tags_str.split(",") if tags_str else []
                    
                    ret_docs.append({
                        "id": doc_id,
                        "document": doc_text,
                        "metadata": doc_meta
                    })
            
            logger.debug(f"Retrieved {len(ret_docs)} records from ChromaDB.")
            return ret_docs
        except Exception as e:
            logger.error(f"Error fetching documents by IDs from ChromaDB: {e}")
            raise

    def delete_all(self):
        """Wipes the collection clean."""
        logger.info(f"Wiping ChromaDB collection '{self.collection_name}'...")
        try:
            self.vectorstore.delete_collection()
            # Re-initialize collection
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=self.persist_dir
            )
            logger.info("ChromaStore wiped clean.")
        except Exception as e:
            logger.error(f"Error wiping ChromaStore: {e}")
            raise

    def count(self) -> int:
        """Returns the total number of items stored in the collection."""
        try:
            # Under the hood, Chroma stores the collection count
            return self.vectorstore._collection.count()
        except Exception as e:
            logger.error(f"Error getting document count from ChromaStore: {e}")
            raise
