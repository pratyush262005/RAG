import os
# Workaround for Python 3.13 Windows environment issue: pop SSLKEYLOGFILE to prevent ssl permission errors
os.environ.pop("SSLKEYLOGFILE", None)

from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DATA_SOURCE_TYPE: str = "json"
    JSON_DATA_PATH: str = "./data/faqs.json"

    # MongoDB (used only as a data SOURCE if DATA_SOURCE_TYPE=mongodb)
    MONGO_URI: Optional[str] = None
    DB_NAME: Optional[str] = None
    COLLECTION_NAME: Optional[str] = None

    # Qdrant Cloud (vector store)
    QDRANT_URL: str
    QDRANT_API_KEY: str
    QDRANT_COLLECTION_NAME: str = "faq_vectors"

    # Embedding & search settings
    EMBED_MODEL: str = "all-MiniLM-L6-v2"
    EMBED_DIM: int = 384  # all-MiniLM-L6-v2 output dimension
    TOP_K: int = 5

    # API Server Settings
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Ensure the .env path is resolved relative to this file
    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

# Singleton instance
settings = Settings()
