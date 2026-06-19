import asyncio
from fastapi import APIRouter, Request
from loguru import logger
from rag_faq.api.schemas import AskRequest, AskResponse, IngestRequest, IngestResponse, HealthResponse

router = APIRouter()


def run_ingestion(app_state, force_reload: bool) -> int:
    """Executes the ingestion pipeline synchronously (called in a background thread).

    Steps:
    1. Fetch raw FAQ documents (from JSON or MongoDB source).
    2. Chunk them into FAQChunk objects.
    3. Embed every chunk with the sentence-transformer model.
    4. Upsert chunks + vectors into Qdrant Cloud.
    """
    from rag_faq.ingestion.json_extractor import JSONExtractor
    from rag_faq.ingestion.chunker import FAQChunker

    config = app_state.settings
    logger.info(
        f"Ingestion started. Source: {config.DATA_SOURCE_TYPE} | "
        f"Force Reload: {force_reload}"
    )

    # Check Qdrant connection
    if not app_state.vector_store.is_connected():
        raise ConnectionError(
            "Qdrant Cloud is unreachable. "
            "Please verify QDRANT_URL and QDRANT_API_KEY in .env."
        )

    # ------------------------------------------------------------------
    # 1. Fetch raw documents from the configured source
    # ------------------------------------------------------------------
    if config.DATA_SOURCE_TYPE.lower() == "json":
        extractor = JSONExtractor(config.JSON_DATA_PATH)
    elif config.DATA_SOURCE_TYPE.lower() == "mongodb":
        from rag_faq.ingestion.mongo_extractor import MongoExtractor
        extractor = MongoExtractor(config)
    else:
        error_msg = (
            f"Unknown DATA_SOURCE_TYPE '{config.DATA_SOURCE_TYPE}'. "
            "Must be 'json' or 'mongodb'."
        )
        logger.error(error_msg)
        raise ValueError(error_msg)

    try:
        raw_docs = extractor.fetch_all()
    finally:
        extractor.close()

    # ------------------------------------------------------------------
    # 2. Chunk
    # ------------------------------------------------------------------
    chunker = FAQChunker()
    chunks = chunker.chunk(raw_docs)

    if not chunks:
        logger.warning("No chunks generated. Ingestion finished with 0 records.")
        return 0

    # ------------------------------------------------------------------
    # 3. Embed every chunk
    # ------------------------------------------------------------------
    logger.info(f"Embedding {len(chunks)} chunks with model '{config.EMBED_MODEL}'...")
    embedder = app_state.embedder
    texts = [chunk.text for chunk in chunks]  # "Q: ...\nA: ..."
    embeddings = embedder.encode(texts)
    logger.info(f"Embedding complete. Shape: {embeddings.shape}")

    # ------------------------------------------------------------------
    # 4. Upsert into Qdrant
    # ------------------------------------------------------------------
    if force_reload:
        logger.info("Force reload requested — wiping existing Qdrant collection...")
        app_state.vector_store.delete_all()

    app_state.vector_store.upsert(chunks, embeddings)

    logger.info(
        f"Ingestion complete. {len(chunks)} chunks embedded and indexed in Qdrant."
    )
    return len(chunks)


# ---------------------------------------------------------------------------
# /ask
# ---------------------------------------------------------------------------

# Minimum cosine similarity score to treat a result as relevant.
# Below this value we tell the user nothing was found.
MIN_RELEVANCE_SCORE = 0.40


@router.post("/ask", response_model=AskResponse)
async def ask(request: Request, payload: AskRequest):
    app_state = request.app.state
    loop = asyncio.get_running_loop()

    def _not_found(question: str, reason: str) -> AskResponse:
        """Return a user-friendly empty response with a plain-text message."""
        logger.info(f"/ask not_found: {reason}")
        return AskResponse(
            question=question,
            results=[],
            total_results=0,
            message=reason,
            not_found=True,
        )

    # Check Qdrant connection
    try:
        is_connected = await loop.run_in_executor(None, app_state.vector_store.is_connected)
    except Exception:
        return _not_found(payload.question, "The search service is temporarily unavailable. Please try again later.")

    if not is_connected:
        return _not_found(payload.question, "The search service is temporarily unavailable. Please try again later.")

    # Check document count
    try:
        count = await loop.run_in_executor(None, app_state.vector_store.count)
        if count == 0:
            return _not_found(payload.question, "No FAQs have been indexed yet. Please run the ingestion step first.")
    except Exception:
        return _not_found(payload.question, "Could not reach the FAQ database. Please try again later.")

    # Run semantic search
    try:
        results = await loop.run_in_executor(
            None,
            app_state.retriever.query,
            payload.question,
            payload.top_k,
        )
    except Exception as e:
        logger.exception("Error in /ask semantic search")
        return _not_found(payload.question, "Something went wrong while searching. Please try again.")

    # Filter out results below the relevance threshold
    relevant = [r for r in results if r.score >= MIN_RELEVANCE_SCORE]
    if not relevant:
        best_score_str = f"{results[0].score:.4f}" if results else "N/A"
        logger.info(
            f"/ask low relevance: best score was {best_score_str} "
            f"(threshold={MIN_RELEVANCE_SCORE})"
        )
        return _not_found(
            payload.question,
            "Sorry, I could not find a relevant answer to your question.",
        )

    response_results = [
        {
            "rank": r.rank,
            "question": r.question,
            "answer": r.answer,
            "score": r.score,
            "category": r.category,
            "tags": r.tags,
        }
        for r in relevant
    ]

    return AskResponse(
        question=payload.question,
        results=response_results,
        total_results=len(response_results),
    )


# ---------------------------------------------------------------------------
# /ingest
# ---------------------------------------------------------------------------

@router.post("/ingest", response_model=IngestResponse)
async def ingest(request: Request, payload: IngestRequest = IngestRequest()):
    app_state = request.app.state
    loop = asyncio.get_running_loop()

    is_connected = await loop.run_in_executor(None, app_state.vector_store.is_connected)
    if not is_connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Qdrant Cloud is unreachable. "
                "Please verify QDRANT_URL and QDRANT_API_KEY in .env."
            ),
        )

    try:
        chunks_count = await loop.run_in_executor(
            None,
            run_ingestion,
            app_state,
            payload.force_reload,
        )
        return IngestResponse(status="success", chunks_ingested=chunks_count)
    except Exception as e:
        logger.exception("Error in /ingest endpoint")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion pipeline failed: {str(e)}",
        )


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse)
async def health(request: Request):
    app_state = request.app.state
    loop = asyncio.get_running_loop()

    is_connected = await loop.run_in_executor(None, app_state.vector_store.is_connected)

    if not is_connected:
        return HealthResponse(
            status="Qdrant Offline",
            mongodb_count=0,
            chroma_count=0,
            faiss_loaded=False,
            embed_model=app_state.settings.EMBED_MODEL,
        )

    try:
        qdrant_count = await loop.run_in_executor(None, app_state.vector_store.count)
        return HealthResponse(
            status="ok",
            mongodb_count=qdrant_count,   # reusing field for compatibility
            chroma_count=qdrant_count,
            faiss_loaded=True,
            embed_model=app_state.settings.EMBED_MODEL,
        )
    except Exception as e:
        logger.exception("Error in /health endpoint")
        return HealthResponse(
            status=f"error: {str(e)}",
            mongodb_count=0,
            chroma_count=0,
            faiss_loaded=False,
            embed_model=app_state.settings.EMBED_MODEL,
        )
