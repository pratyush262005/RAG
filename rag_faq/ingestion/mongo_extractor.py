from typing import List
from pymongo import MongoClient
from bson import ObjectId
from datetime import datetime
from loguru import logger

class MongoExtractor:
    def __init__(self, config):
        self.uri = config.MONGO_URI
        self.db_name = config.DB_NAME
        self.collection_name = config.COLLECTION_NAME
        
        logger.info(f"Connecting to MongoDB at: {self.uri}")
        try:
            # We set a short serverSelectionTimeoutMS so we fail fast if server is unreachable
            self.client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
            # Trigger a ping command to verify connection
            self.client.admin.command('ping')
            
            self.db = self.client[self.db_name]
            self.collection = self.db[self.collection_name]
            logger.info("Successfully connected to MongoDB database and collection.")
        except Exception as e:
            error_msg = f"Failed to connect to MongoDB at URI: {self.uri}. Details: {e}"
            logger.error(error_msg)
            raise ConnectionError(error_msg) from e

    def fetch_all(self) -> List[dict]:
        """Fetches all documents from MongoDB and converts BSON ObjectIds & datetimes to strings."""
        try:
            cursor = self.collection.find({})
            documents = list(cursor)
            logger.info(f"Fetched {len(documents)} raw documents from MongoDB collection '{self.collection_name}'.")
            
            processed_docs = []
            for doc in documents:
                # Convert ObjectId to string
                if "_id" in doc:
                    doc["_id"] = str(doc["_id"])
                
                # Convert datetime fields to ISO string
                for key, val in doc.items():
                    if isinstance(val, datetime):
                        doc[key] = val.isoformat()
                    elif isinstance(val, list):
                        # Handle datetime conversions in sub-documents if any
                        for i, item in enumerate(val):
                            if isinstance(item, dict):
                                for sub_key, sub_val in item.items():
                                    if isinstance(sub_val, datetime):
                                        item[sub_key] = sub_val.isoformat()
                processed_docs.append(doc)
                
            return processed_docs
        except Exception as e:
            logger.error(f"Error fetching documents from MongoDB: {e}")
            raise

    def close(self):
        """Closes the MongoDB connection."""
        if hasattr(self, 'client') and self.client:
            self.client.close()
            logger.info("MongoDB connection closed.")
