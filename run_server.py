#!/usr/bin/env python3
"""
NASA Bioscience Publications Dashboard Server
Advanced AI-powered analysis platform for space biology research
"""

import uvicorn
import os
import sys
from pathlib import Path

# Add the current directory to Python path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

from main import app

if __name__ == "__main__":
    print("NASA Bioscience Publications Dashboard")
    print("AI-Powered Space Biology Research Analysis")
    print("=" * 50)
    
    # Check for required directories
    required_dirs = ["uploads", "temp", "logs"]
    for dir_name in required_dirs:
        os.makedirs(dir_name, exist_ok=True)
        print(f"{dir_name}/ directory ready")

    print("\nStarting server...")
    print("API Documentation: http://localhost:8000/docs")
    print("Health Check: http://localhost:8000/api/v1/health")
    print("=" * 50)
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
        workers=1,
        access_log=True
    )