import os
import dotenv
from pathlib import Path

# Load environment variables
dotenv.load_dotenv()


class Config:
    # API Keys
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    MONGO_URI = os.getenv("MONGO_URI")

    # Database
    DB_NAME = os.getenv("DB_NAME", "MasterRAG")
    CHUNK_COLLECTION = "chunks"
    IMAGE_COLLECTION = "images"
    DOCUMENT_COLLECTION = "documents"
    USERS_COLLECTION = "users"
    HISTORY_COLLECTION = "query_history"

    # Auth
    JWT_SECRET = os.getenv("JWT_SECRET", "change-me-in-production-use-a-real-secret")
    JWT_ALGORITHM = "HS256"
    JWT_EXPIRE_HOURS = 24

    # Models (configurable via .env)
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")

    # Paths
    BASE_DIR = Path(__file__).parent
    OUTPUT_DIR = BASE_DIR / "output"
    MODEL_DIR = BASE_DIR / "models"
    DATA_DIR = BASE_DIR / "data"
    UPLOAD_DIR = BASE_DIR / "uploads"
    STATIC_DIR = BASE_DIR / "static"

    # YOLO Settings
    YOLO_MODEL_PATH = MODEL_DIR / "yolo11n_doc_layout.pt"
    YOLO_REPO_ID = "Armaggheddon/yolo11-document-layout"
    YOLO_FILENAME = "yolo11n_doc_layout.pt"

    # Retrieval & RRF
    RETRIEVAL_TOP_K = 5
    RRF_K = 60
    CHUNK_MULTIPLIER = 10

    # Chunking (Word-based)
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 100

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls):
        """Validate critical configuration"""
        missing = []
        if not cls.GOOGLE_API_KEY:
            missing.append("GOOGLE_API_KEY")
        if not cls.MONGO_URI:
            missing.append("MONGO_URI")

        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}"
            )


# Ensure directories exist
Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
Config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
Config.STATIC_DIR.mkdir(parents=True, exist_ok=True)
