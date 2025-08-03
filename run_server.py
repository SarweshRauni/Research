#!/usr/bin/env python3
"""
EMR Medical Summary System Server Launcher

This script provides a convenient way to start the EMR medical summary server
with proper configuration and error handling.
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if required dependencies are installed."""
    required_packages = [
        'fastapi',
        'uvicorn',
        'pydantic',
        'pandas',
        'numpy',
        'spacy',
        'transformers',
        'sentence-transformers'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing required packages: {', '.join(missing_packages)}")
        logger.error("Please install them using: pip install -r requirements.txt")
        return False
    
    return True

def check_spacy_model():
    """Check if spaCy English model is downloaded."""
    try:
        import spacy
        spacy.load("en_core_web_sm")
        return True
    except OSError:
        logger.error("spaCy English model not found.")
        logger.error("Please download it using: python -m spacy download en_core_web_sm")
        return False

def create_directories():
    """Create necessary directories."""
    directories = [
        "app",
        "app/models",
        "app/services",
        "app/api",
        "static",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    logger.info("Created necessary directories")

def setup_environment():
    """Set up environment variables."""
    env_vars = {
        'PYTHONPATH': os.path.abspath('.'),
        'TOKENIZERS_PARALLELISM': 'false',  # Avoid transformer warnings
    }
    
    for key, value in env_vars.items():
        os.environ[key] = value
    
    logger.info("Environment variables configured")

def main():
    """Main function to start the server."""
    logger.info("🏥 EMR Medical Summary System - Starting Server")
    
    # Check if we're in the right directory
    if not Path("app").exists():
        logger.error("Please run this script from the project root directory")
        sys.exit(1)
    
    # Create necessary directories
    create_directories()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check spaCy model
    if not check_spacy_model():
        logger.warning("spaCy model not found, some NLP features may not work properly")
    
    # Setup environment
    setup_environment()
    
    # Server configuration
    host = os.getenv('API_HOST', '0.0.0.0')
    port = int(os.getenv('API_PORT', 8000))
    reload = os.getenv('DEBUG', 'True').lower() == 'true'
    
    logger.info(f"Starting server at http://{host}:{port}")
    logger.info(f"Reload mode: {reload}")
    logger.info("API Documentation: http://localhost:8000/docs")
    logger.info("Web Interface: http://localhost:8000")
    
    # Start the server
    try:
        import uvicorn
        uvicorn.run(
            "app.api.main:app",
            host=host,
            port=port,
            reload=reload,
            log_level="info",
            access_log=True
        )
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Error starting server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()