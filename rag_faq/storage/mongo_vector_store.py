from pymongo import MongoClient, UpdateOne, TEXT
from loguru import logger
from typing import List, Tuple, Dict, Any
from rag_faq.ingestion.chunker import FAQChunk

class MongoVectorStore:
    def __init__(self, config, embedding_function=None):
        self.uri = config.MONGO_URI
        self.db_name = config.DB_NAME
        self.collection_name = config.COLLECTION_NAME
        self.client = None
        self.db = None
        self.collection = None
        
        try:
            self.connect()
        except Exception as e:
            logger.warning(f"Initial MongoDB connection failed: {e}. Will reconnect lazily on operations.")

    def connect(self):
        """Attempts to connect to MongoDB and pings the server."""
        if self.client is not None:
            return
            
        logger.info(f"Connecting to MongoDB at: {self.uri}")
        self.client = MongoClient(self.uri, serverSelectionTimeoutMS=2000)
        self.client.admin.command('ping')
        self.db = self.client[self.db_name]
        self.collection = self.db[self.collection_name]
        logger.info("Successfully connected to MongoDB.")
        self._ensure_text_index()

    def is_connected(self) -> bool:
        """Pings the database to check if connected, trying to reconnect if not."""
        try:
            if self.client is None:
                self.connect()
            else:
                self.client.admin.command('ping')
            return True
        except Exception as e:
            logger.warning(f"MongoDB health check/connection failed: {e}")
            self.client = None
            self.db = None
            self.collection = None
            return False

    def _ensure_text_index(self):
        """Creates a text index on question and answer fields to enable native text search."""
        if self.collection is None:
            return
        try:
            indexes = self.collection.index_information()
            text_index_exists = any(idx.get("weights") for idx in indexes.values())
            
            if not text_index_exists:
                logger.info("Creating MongoDB text search index on question and answer fields...")
                self.collection.create_index(
                    [("question", TEXT), ("answer", TEXT)],
                    weights={"question": 10, "answer": 2},
                    name="faq_text_index"
                )
                logger.info("MongoDB text search index created successfully.")
            else:
                logger.debug("MongoDB text search index already exists.")
        except Exception as e:
            logger.error(f"Failed to ensure/create MongoDB text index: {e}")

    def upsert(self, chunks: List[FAQChunk], embeddings=None):
        """Upserts FAQ chunks into the MongoDB collection without embeddings."""
        self.connect()
        if not chunks:
            logger.warning("No chunks to upsert into MongoDB.")
            return

        logger.info(f"Upserting {len(chunks)} chunks into MongoDB...")
        operations = []
        for c in chunks:
            doc = {
                "faq_id": c.metadata.get("source_doc_id", c.id),
                "question": c.question,
                "answer": c.answer,
                "section": c.metadata.get("section", "admin"),
                "source": c.metadata.get("source", "manual"),
                "category": c.metadata.get("category", "general"),
                "tags": c.metadata.get("tags", []),
                "created_at": c.metadata.get("created_at", "")
            }
            query = {"question": c.question}
            operations.append(UpdateOne(query, {"$set": doc}, upsert=True))
            
        try:
            if operations:
                result = self.collection.bulk_write(operations)
                logger.info(f"MongoDB bulk write results: matched={result.matched_count}, upserted={result.upserted_count}, modified={result.modified_count}")
        except Exception as e:
            logger.error(f"Error during MongoDB bulk write: {e}")
            raise

    def search(self, query_text: str, top_k: int) -> List[Tuple[Dict[str, Any], float]]:
        """Searches MongoDB using native text search (lexical search)."""
        self.connect()
        if not query_text:
            return []
            
        logger.info(f"Executing MongoDB text search for: '{query_text}' | top_k={top_k}")
        try:
            cursor = self.collection.find(
                {"$text": {"$search": query_text}},
                {"score": {"$meta": "textScore"}}
            ).sort([("score", {"$meta": "textScore"})]).limit(top_k)
            
            results = []
            for doc in cursor:
                score = doc.get("score", 0.0)
                clean_doc = {k: v for k, v in doc.items() if k != "_id"}
                if "_id" in doc:
                    clean_doc["_id"] = str(doc["_id"])
                results.append((clean_doc, float(score)))
                
            logger.info(f"MongoDB text search returned {len(results)} matches.")
            return results
        except Exception as e:
            logger.error(f"MongoDB text search failed: {e}")
            raise

    def count(self) -> int:
        """Returns number of documents in collection."""
        self.connect()
        try:
            return self.collection.count_documents({})
        except Exception as e:
            logger.error(f"Failed to get count from MongoDB: {e}")
            raise

    def delete_all(self):
        """Wipes the collection."""
        self.connect()
        try:
            result = self.collection.delete_many({})
            logger.info(f"Wiped MongoDB collection '{self.collection_name}'. Deleted {result.deleted_count} documents.")
        except Exception as e:
            logger.error(f"Failed to wipe MongoDB collection: {e}")
            raise
