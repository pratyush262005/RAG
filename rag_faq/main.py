import os
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from rag_faq.config import settings
from rag_faq.storage.qdrant_vector_store import QdrantVectorStore
from rag_faq.ingestion.embedder import Embedder
from rag_faq.retrieval.retriever import Retriever
from rag_faq.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------
    logger.info("Initialising RAG FAQ System (Qdrant Cloud + Semantic Search)...")

    # 1. Connect to Qdrant Cloud (creates collection if absent)
    vector_store = QdrantVectorStore(settings)

    # 2. Load embedding model
    embedder = Embedder(settings.EMBED_MODEL)

    # 3. Build retriever (needs both vector_store AND embedder)
    retriever = Retriever(settings, vector_store, embedder)

    # 4. Populate app state
    app.state.settings = settings
    app.state.vector_store = vector_store
    app.state.embedder = embedder
    app.state.retriever = retriever

    logger.info("Startup complete. Qdrant semantic search is active.")

    yield

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    logger.info("RAG FAQ System shutting down cleanly.")


# Create FastAPI application
app = FastAPI(
    title="RAG FAQ System",
    description=(
        "A Retrieval-Augmented Generation FAQ system powered by "
        "Qdrant Cloud vector search and sentence-transformer embeddings."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(router, prefix="")

if __name__ == "__main__":
    logger.info(f"Starting server on {settings.API_HOST}:{settings.API_PORT}...")
    uvicorn.run(
        "rag_faq.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False,
    )
