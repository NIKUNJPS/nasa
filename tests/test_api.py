import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    assert "NASA Bioscience Publications Dashboard" in response.json()["message"]

def test_health_check():
    """Test health check endpoint"""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] in ["healthy", "degraded"]

def test_session_management():
    """Test session creation and management"""
    # Create session
    response = client.post("/api/v1/upload", files={})
    assert response.status_code in [200, 400]  # 400 because no files
    
    if response.status_code == 200:
        session_id = response.json()["session_id"]
        
        # Get session status
        response = client.get(f"/api/v1/session/{session_id}")
        assert response.status_code == 200
        
        # Delete session
        response = client.delete(f"/api/v1/session/{session_id}")
        assert response.status_code == 200

def test_summarize_endpoint():
    """Test summarization endpoint"""
    response = client.post(
        "/api/v1/summarize",
        data={"text": "This is a test document about NASA space biology research."}
    )
    assert response.status_code == 200
    assert "summary" in response.json()