import time
from loguru import logger

from rag_faq.config import settings
from rag_faq.ingestion.json_extractor import JSONExtractor
from rag_faq.ingestion.mongo_extractor import MongoExtractor
from rag_faq.ingestion.chunker import FAQChunker
from rag_faq.storage.mongo_vector_store import MongoVectorStore

def run_pipeline():
    logger.info("=================================================================")
    logger.info("STARTING RAG FAQ INGESTION PIPELINE (NO EMBEDDINGS)")
    logger.info("=================================================================")
    start_time = time.time()
    
    # Initialize vector store
    vector_store = MongoVectorStore(settings)

    # 1. Fetch documents
    logger.info(f"Step 1: Fetching documents from source: '{settings.DATA_SOURCE_TYPE}'")
    
    if settings.DATA_SOURCE_TYPE.lower() == "mongodb":
        # Check if collection is empty, seed from JSON if so
        try:
            if vector_store.count() == 0:
                logger.info("MongoDB collection is empty. Seeding from JSON source first...")
                json_extractor = JSONExtractor(settings.JSON_DATA_PATH)
                try:
                    seed_docs = json_extractor.fetch_all()
                    vector_store.collection.insert_many(seed_docs)
                    logger.info(f"Seeded {len(seed_docs)} documents into MongoDB collection.")
                finally:
                    json_extractor.close()
        except Exception as e:
            logger.warning(f"Could not automatically seed MongoDB collection: {e}")

    if settings.DATA_SOURCE_TYPE.lower() == "json":
        extractor = JSONExtractor(settings.JSON_DATA_PATH)
    elif settings.DATA_SOURCE_TYPE.lower() == "mongodb":
        extractor = MongoExtractor(settings)
    else:
        error_msg = f"Unknown DATA_SOURCE_TYPE '{settings.DATA_SOURCE_TYPE}' configured. Must be 'json' or 'mongodb'."
        logger.error(error_msg)
        raise ValueError(error_msg)

    try:
        raw_docs = extractor.fetch_all()
    except Exception as e:
        logger.error(f"Extraction failed: {e}")
        raise
    finally:
        extractor.close()

    num_docs = len(raw_docs)
    logger.info(f"Step 1 Complete: Fetched {num_docs} raw documents.")

    # 2. Chunk documents
    logger.info("Step 2: Chunking documents into Q+A pairs...")
    chunker = FAQChunker()
    chunks = chunker.chunk(raw_docs)
    num_chunks = len(chunks)
    logger.info(f"Step 2 Complete: Created {num_chunks} chunks.")

    if num_chunks == 0:
        logger.warning("No FAQ chunks to process. Ingestion terminated.")
        return

    # 3. Upsert to MongoStore (without embeddings)
    logger.info("Step 3: Updating MongoDB collection...")
    
    # Clear vector store if running JSON source mode
    if settings.DATA_SOURCE_TYPE.lower() == "json":
        vector_store.delete_all()
    
    vector_store.upsert(chunks)
    logger.info("Step 3 Complete: MongoDB database updated successfully.")

    duration = time.time() - start_time
    logger.info("=================================================================")
    logger.info(f"PIPELINE COMPLETED SUCCESSFULLY in {duration:.2f} seconds")
    logger.info("=================================================================")

    # Print summary table to console
    summary_table = (
        "\n"
        " =================================================================\n"
        "  INGESTION PIPELINE RUN SUMMARY (TEXT SEARCH)                  \n"
        " =================================================================\n"
        f"  Data Source Type:     {settings.DATA_SOURCE_TYPE.upper()}\n"
        f"  Raw Documents Read:   {num_docs}\n"
        f"  Valid Chunks Generated: {num_chunks}\n"
        f"  MongoDB Document Count: {vector_store.count()} documents\n"
        " =================================================================\n"
    )
    print(summary_table)

if __name__ == "__main__":
    run_pipeline()
