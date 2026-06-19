import os
import sys
import json
import time
from datetime import datetime
from loguru import logger

# Add project root directory to python path to ensure rag_faq can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rag_faq.config import settings
from rag_faq.storage.mongo_vector_store import MongoVectorStore
from rag_faq.ingestion.chunker import FAQChunker

def run_admin_append():
    print("=================================================================")
    print(" ADMIN FAQ MANUAL PUSH PANEL (NO EMBEDDINGS)                    ")
    print("=================================================================")

    # 1. Resolve JSON file path
    json_path = settings.JSON_DATA_PATH
    if not os.path.isabs(json_path):
        json_path = os.path.abspath(json_path)

    if not os.path.exists(json_path):
        # Fallback path lookup
        script_dir = os.path.dirname(os.path.abspath(__file__))
        json_path = os.path.abspath(os.path.join(script_dir, "..", "data", "faqs.json"))

    print(f"Loading local FAQ JSON database from: {json_path}")
    
    # 2. Read existing FAQs and check length before
    faqs = []
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                faqs = json.load(f)
            if not isinstance(faqs, list):
                faqs = [faqs]
        except Exception as e:
            logger.error(f"Failed to read/parse local JSON: {e}")
            print("Error loading existing JSON database. Exiting.")
            return

    faq_length_before = len(faqs)
    print(f"Current FAQ database size (Before): {faq_length_before} items.")

    # 3. Ask for the number of FAQs to append
    try:
        num_to_add_str = input("\nEnter the number of FAQs to append: ").strip()
        if not num_to_add_str:
            print("Operation cancelled.")
            return
        num_to_add = int(num_to_add_str)
        if num_to_add <= 0:
            print("Number of FAQs must be greater than 0. Exiting.")
            return
    except ValueError:
        print("Invalid input. Please enter a valid integer.")
        return

    # 4. Ask for question and answer for each new FAQ
    new_items = []
    ts = int(time.time())
    for i in range(num_to_add):
        print(f"\n--- Entering FAQ #{i+1} of {num_to_add} ---")
        question = input("Enter FAQ Question: ").strip()
        while not question:
            print("Question cannot be empty.")
            question = input("Enter FAQ Question: ").strip()
            
        answer = input("Enter FAQ Answer: ").strip()
        while not answer:
            print("Answer cannot be empty.")
            answer = input("Enter FAQ Answer: ").strip()

        # Build clean JSON schema matching existing data structure
        new_faq = {
            "faq_id": f"q-admin-{ts}-{i}",
            "question": question,
            "answer": answer,
            "section": "admin",
            "source": "manual",
            "category": "general",
            "tags": ["admin", "manual"],
            "created_at": datetime.now().isoformat()
        }
        new_items.append(new_faq)
        faqs.append(new_faq)

    # 5. Save/append back to local JSON file
    try:
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(faqs, f, indent=4)
        print(f"\nSuccessfully saved all FAQs to local JSON file.")
    except Exception as e:
        logger.error(f"Failed to save to JSON file: {e}")
        print("Failed to update local JSON file. Exiting.")
        return

    # 6. Read length after and determine newly added items
    faq_length_after = len(faqs)
    print(f"New FAQ database size (After): {faq_length_after} items.")
    
    # Calculate the number of new items by subtracting length before from length after
    num_new = faq_length_after - faq_length_before
    if num_new <= 0:
        print("No new FAQs were appended. Ingestion skipped.")
        return

    # Slice the newly added ones from the last elements
    new_faqs_to_ingest = faqs[faq_length_before:faq_length_after]
    print(f"Extracted {len(new_faqs_to_ingest)} new FAQs from JSON for incremental ingestion.")

    # 7. Run ingestion pipeline ONLY for the new FAQs
    print("\nRunning incremental ingestion pipeline for new FAQs...")
    try:
        vector_store = MongoVectorStore(settings)

        # Chunk the new FAQs
        chunker = FAQChunker()
        chunks = chunker.chunk(new_faqs_to_ingest)
        
        if not chunks:
            print("No valid chunks were generated from the new FAQs. Ingestion skipped.")
            return

        # Upsert the new chunks directly into the MongoDB collection
        # We do NOT call delete_all() here since we are only adding the new ones
        vector_store.upsert(chunks)
        
        print("\n=================================================================")
        print(" INCREMENTAL INGESTION COMPLETED SUCCESSFULLY                   ")
        print("=================================================================")
        print(f"  New FAQs Added to JSON: {num_new}")
        print(f"  New Chunks Ingested:    {len(chunks)}")
        print(f"  Total MongoDB Count:    {vector_store.count()} documents")
        print("=================================================================")

    except Exception as e:
        logger.exception("Failed running incremental ingestion pipeline")
        print(f"An error occurred during incremental ingestion: {e}")

if __name__ == "__main__":
    run_admin_append()
