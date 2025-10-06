import os
from typing import List, Dict, Any
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # API Settings
    PROJECT_NAME: str = "NASA Bioscience Publications Dashboard"
    VERSION: str = "3.0.0"
    API_V1_STR: str = "/api/v1"
    DESCRIPTION: str = "AI-powered analysis platform for NASA bioscience research publications"
    
    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    RELOAD: bool = True
    
    # File Upload Settings
    UPLOAD_DIR: str = "uploads"
    TEMP_DIR: str = "temp"
    MAX_FILE_SIZE: int = 100 * 1024 * 1024  # 100MB
    ALLOWED_EXTENSIONS: List[str] = [".pdf", ".txt"]
    
    # AI Model Settings
    SUMMARIZATION_MODEL: str = "facebook/bart-large-cnn"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    SENTENCE_MODEL: str = "sentence-transformers/all-mpnet-base-v2"
    
    # NASA Mission Framework
    NASA_MISSIONS: Dict[str, Any] = {
        "artemis": {
            "name": "Artemis Program",
            "focus": "Lunar Exploration and Sustainable Presence",
            "keywords": ["lunar", "moon", "artemis", "gateway", "surface"]
        },
        "iss": {
            "name": "International Space Station",
            "focus": "Microgravity Research and Technology Development",
            "keywords": ["iss", "microgravity", "space station", "orbital"]
        },
        "mars": {
            "name": "Mars Exploration",
            "focus": "Red Planet Exploration and Human Mission Preparation", 
            "keywords": ["mars", "martian", "red planet", "perseverance"]
        },
        "space_biology": {
            "name": "Space Biology",
            "focus": "Biological Systems in Space Environment",
            "keywords": ["biology", "organism", "cellular", "molecular", "genetic"]
        }
    }
    
    # Analysis Parameters
    SUMMARY_LINES: int = 10
    MAX_DOCUMENT_LENGTH: int = 50000
    SIMILARITY_THRESHOLD: float = 0.7
    BATCH_SIZE: int = 5
    
    # Database Settings
    DATABASE_URL: str = "sqlite:///./nasa_bioscience.db"
    
    # Cache Settings
    REDIS_URL: str = "redis://localhost:6379"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()