from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import logging
import os
from app.utils.config import setup_logging
from app.api.endpoints import router as api_router
from config.settings import settings

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.DESCRIPTION,
    version=settings.VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    contact={
        "name": "NASA Bioscience AI Team",
        "url": "https://nasa.gov",
        "email": "bioscience-ai@nasa.gov",
    },
    license_info={
        "name": "NASA Open Source Agreement",
        "url": "https://code.nasa.gov",
    }
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
os.makedirs("uploads", exist_ok=True)
os.makedirs("temp", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Include API router
app.include_router(api_router, prefix=settings.API_V1_STR)

@app.get("/")
async def root():
    return {
        "message": "NASA Bioscience Publications Dashboard API",
        "version": settings.VERSION,
        "status": "operational",
        "description": "Advanced AI-powered analysis platform for NASA bioscience research publications",
        "endpoints": {
            "upload": "POST /api/v1/upload - Upload and analyze PDF documents",
            "summarize": "POST /api/v1/summarize - Generate AI-powered summaries", 
            "analyze": "POST /api/v1/analyze/mission-impact - Analyze mission relevance",
            "search": "POST /api/v1/search - Search across documents",
            "visualize": "GET /api/v1/visualizations/{session_id} - Get interactive visualizations"
        },
        "documentation": "/docs",
        "health_check": "/api/v1/health"
    }

@app.on_event("startup")
async def startup_event():
    logger.info(f"🚀 Starting {settings.PROJECT_NAME} v{settings.VERSION}")
    logger.info("📊 Initializing AI models and services...")
    
    # Ensure required directories exist
    for directory in ["uploads", "temp", "logs"]:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"✅ Created directory: {directory}")
    
    logger.info("🎯 NASA Bioscience Dashboard ready for operation!")

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("🛑 Shutting down NASA Bioscience Publications Dashboard API")
    logger.info("👋 Thank you for using NASA AI services!")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.RELOAD,
        log_level="info"
    )