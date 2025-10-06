import os
import logging
import sys
from typing import Dict, Any
from datetime import datetime

def setup_logging():
    """Configure comprehensive application logging"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        handlers=[
            logging.FileHandler(f'{log_dir}/nasa_dashboard_{datetime.now().strftime("%Y%m%d")}.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Set specific log levels for noisy libraries
    logging.getLogger('transformers').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)

def get_nasa_taxonomy() -> Dict[str, Any]:
    """NASA-specific research taxonomy"""
    return {
        "research_areas": {
            "plant_biology": ["plant growth", "crop production", "photosynthesis", "gravitropism"],
            "microbial_studies": ["microorganisms", "bacteria", "fungi", "bioregenerative"],
            "human_biology": ["astronaut health", "bone density", "muscle atrophy", "radiation"],
            "animal_studies": ["rodents", "drosophila", "c elegans", "vertebrates"],
            "molecular_biology": ["gene expression", "proteomics", "transcriptomics", "epigenetics"]
        },
        "mission_phases": {
            "preflight": ["ground control", "baseline", "preparation"],
            "in_flight": ["microgravity", "spaceflight", "orbital"],
            "postflight": ["recovery", "readaptation", "long_term_effects"]
        },
        "technology_areas": {
            "life_support": ["ECLSS", "air revitalization", "water recovery"],
            "habitat_systems": ["plant growth chambers", "biological systems"],
            "monitoring": ["sensors", "telemetry", "real_time_analysis"]
        }
    }

def get_ai_model_config() -> Dict[str, Any]:
    """Advanced AI model configuration"""
    return {
        "summarization": {
            "primary_model": "facebook/bart-large-cnn",
            "fallback_model": "t5-small",
            "max_length": 200,
            "min_length": 50,
            "temperature": 0.7,
            "repetition_penalty": 1.2
        },
        "embedding": {
            "model_name": "all-MiniLM-L6-v2",
            "dimensions": 384,
            "device": "auto"
        },
        "clustering": {
            "algorithm": "kmeans",
            "max_clusters": 8,
            "similarity_threshold": 0.75
        },
        "ner": {
            "entities": ["MISSION", "ORGANISM", "MEASUREMENT", "FACILITY"],
            "confidence_threshold": 0.8
        }
    }