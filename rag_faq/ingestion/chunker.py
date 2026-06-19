import hashlib
from dataclasses import dataclass
from typing import List, Optional
from loguru import logger

@dataclass
class FAQChunk:
    id: str
    question: str
    answer: str
    text: str
    metadata: dict

class FAQChunker:
    def chunk(self, raw_docs: List[dict]) -> List[FAQChunk]:
        """Chunks MongoDB/JSON documents into a list of FAQChunk objects.
        
        Supports Shape A (single FAQ) and Shape B (nested FAQs).
        Skips any FAQ chunk that has an empty question or answer.
        """
        logger.info(f"Starting chunking of {len(raw_docs)} raw documents...")
        chunks: List[FAQChunk] = []

        for idx, doc in enumerate(raw_docs):
            doc_id = str(doc.get("_id", f"doc_{idx}"))
            category = doc.get("category", "general")
            # Ensure category is a string
            if not isinstance(category, str):
                category = str(category)
                
            tags = doc.get("tags", [])
            if not isinstance(tags, list):
                tags = [tags] if tags else []
            tags = [str(t) for t in tags]

            created_at = doc.get("created_at")
            if created_at is not None and not isinstance(created_at, str):
                # If it's a datetime object, serialize it
                if hasattr(created_at, "isoformat"):
                    created_at = created_at.isoformat()
                else:
                    created_at = str(created_at)

            # Check if this is Shape B (has a nested faqs list)
            if "faqs" in doc and isinstance(doc["faqs"], list):
                logger.debug(f"Parsing document {doc_id} as Shape B (nested list).")
                for sub_idx, faq_item in enumerate(doc["faqs"]):
                    if not isinstance(faq_item, dict):
                        logger.warning(f"Skipping non-dict FAQ item in document {doc_id} at position {sub_idx}.")
                        continue
                    
                    question = faq_item.get("question")
                    answer = faq_item.get("answer")
                    
                    chunk = self._create_chunk(
                        question=question,
                        answer=answer,
                        category=category,
                        tags=tags,
                        source_doc_id=doc_id,
                        created_at=created_at,
                        sub_index=sub_idx
                    )
                    if chunk:
                        chunks.append(chunk)

            # Shape A (single Q+A document)
            elif "question" in doc or "answer" in doc:
                logger.debug(f"Parsing document {doc_id} as Shape A (single FAQ).")
                question = doc.get("question")
                answer = doc.get("answer")
                
                chunk = self._create_chunk(
                    question=question,
                    answer=answer,
                    category=category,
                    tags=tags,
                    source_doc_id=doc_id,
                    created_at=created_at
                )
                if chunk:
                    chunks.append(chunk)
            else:
                logger.warning(f"Document {doc_id} does not conform to Shape A or Shape B. Skipping.")

        logger.info(f"Chunking completed. Produced {len(chunks)} chunks from {len(raw_docs)} documents.")
        return chunks

    def _create_chunk(
        self,
        question: Optional[str],
        answer: Optional[str],
        category: str,
        tags: List[str],
        source_doc_id: str,
        created_at: Optional[str],
        sub_index: Optional[int] = None
    ) -> Optional[FAQChunk]:
        """Helper to validate fields, generate deterministic ID, and construct FAQChunk."""
        if not question or not answer:
            logger.warning(
                f"Skipping empty FAQ chunk. "
                f"source_doc_id={source_doc_id}, sub_index={sub_index}. "
                f"Question: {repr(question)}, Answer: {repr(answer)}"
            )
            return None
        
        q_str = str(question).strip()
        a_str = str(answer).strip()
        
        if not q_str or not a_str:
            logger.warning(
                f"Skipping blank/empty FAQ chunk after stripping. "
                f"source_doc_id={source_doc_id}, sub_index={sub_index}"
            )
            return None

        # Deterministic ID generation: sha256(question)[:16]
        sha256_hash = hashlib.sha256(q_str.encode('utf-8')).hexdigest()
        chunk_id = sha256_hash[:16]

        text = f"Q: {q_str}\nA: {a_str}"
        
        metadata = {
            "question": q_str,
            "answer": a_str,
            "category": category,
            "tags": tags,
            "source_doc_id": source_doc_id,
            "created_at": created_at if created_at else ""
        }
        
        logger.debug(f"Generated chunk {chunk_id} for question: {q_str[:40]}...")
        return FAQChunk(
            id=chunk_id,
            question=q_str,
            answer=a_str,
            text=text,
            metadata=metadata
        )
