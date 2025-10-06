from fastapi import Header, HTTPException, Depends
from typing import Optional
import logging

logger = logging.getLogger(__name__)

async def verify_api_key(x_api_key: Optional[str] = Header(None)):
    """Verify API key for protected endpoints"""
    # In production, use proper API key validation
    if not x_api_key:
        raise HTTPException(status_code=401, detail="API key required")
    
    # Simple validation - replace with proper authentication
    valid_keys = ["nasa_bioscience_2024", "demo_key_2024"]
    if x_api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    return x_api_key

async def get_session_manager():
    """Dependency for session management"""
    from app.api.endpoints import SessionManager
    return SessionManager

async def get_ai_analyzer():
    """Dependency for AI analyzer"""
    from app.services.ai_analyzer import AdvancedAIAnalyzer
    return AdvancedAIAnalyzer()

async def get_pdf_processor():
    """Dependency for PDF processor"""
    from app.services.pdf_processor import AdvancedPDFProcessor
    return AdvancedPDFProcessor()