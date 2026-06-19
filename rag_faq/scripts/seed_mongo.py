import json
import os
from datetime import datetime
from bson import ObjectId
from pymongo import MongoClient
from loguru import logger

from rag_faq.config import settings

def seed_database():
    logger.info("Starting MongoDB seeding process...")
    
    # 1. Resolve faqs.json file path
    # Try resolving relative to this script directory, or use setting path
    json_path = settings.JSON_DATA_PATH
    if not os.path.isabs(json_path):
        # Resolve relative to the root project directory (exec path)
        json_path = os.path.abspath(json_path)

    logger.info(f"Reading seed data from: {json_path}")
    if not os.path.exists(json_path):
        # Try relative to the script directory if run differently
        script_dir = os.path.dirname(os.path.abspath(__file__))
        json_path = os.path.abspath(os.path.join(script_dir, "..", "data", "faqs.json"))
        logger.info(f"Fallback seed path lookup: {json_path}")
        if not os.path.exists(json_path):
            logger.error("Seed file 'faqs.json' not found anywhere.")
            return

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        logger.info(f"Successfully loaded {len(documents)} documents from JSON.")
    except Exception as e:
        logger.error(f"Failed to read seed file: {e}")
        return

    # 2. Connect to MongoDB
    logger.info(f"Connecting to MongoDB: {settings.MONGO_URI}...")
    try:
        client = MongoClient(settings.MONGO_URI, serverSelectionTimeoutMS=5000)
        # Verify connection
        client.admin.command('ping')
        db = client[settings.DB_NAME]
        collection = db[settings.COLLECTION_NAME]
    except Exception as e:
        logger.error(f"MongoDB connection failed: {e}. Cannot seed database.")
        logger.error("Please verify that MongoDB is running locally or check your MONGO_URI in .env.")
        return

    # 3. Process documents to conform to MongoDB format (ObjectId and datetime)
    processed_docs = []
    for doc in documents:
        # Shallow copy to avoid mutating cache
        doc_copy = doc.copy()
        
        # Convert hex string ID to BSON ObjectId
        if "_id" in doc_copy:
            try:
                doc_copy["_id"] = ObjectId(doc_copy["_id"])
            except Exception:
                logger.warning(f"Could not convert _id '{doc_copy['_id']}' to ObjectId. Keeping as string.")
                
        # Convert ISO datetime string to Python datetime object (translates to ISODate in MongoDB)
        if "created_at" in doc_copy and doc_copy["created_at"]:
            try:
                # Support "YYYY-MM-DDTHH:MM:SSZ" format (removing Z for standard isoformat parser if needed)
                date_str = doc_copy["created_at"]
                if date_str.endswith("Z"):
                    date_str = date_str[:-1]
                doc_copy["created_at"] = datetime.fromisoformat(date_str)
            except Exception as e:
                logger.warning(f"Failed to parse created_at '{doc_copy['created_at']}': {e}. Keeping as string.")
                
        processed_docs.append(doc_copy)

    # 4. Insert into collection
    try:
        # Clear existing collection data to ensure a fresh clean seed
        logger.info(f"Clearing collection '{settings.COLLECTION_NAME}' in database '{settings.DB_NAME}'...")
        delete_result = collection.delete_many({})
        logger.info(f"Deleted {delete_result.deleted_count} old documents.")
        
        logger.info(f"Inserting {len(processed_docs)} documents into collection '{settings.COLLECTION_NAME}'...")
        insert_result = collection.insert_many(processed_docs)
        logger.info(f"Successfully inserted {len(insert_result.inserted_ids)} documents.")
        
    except Exception as e:
        logger.error(f"Error during collection seeding: {e}")
    finally:
        client.close()
        logger.info("MongoDB connection closed.")

if __name__ == "__main__":
    seed_database()
