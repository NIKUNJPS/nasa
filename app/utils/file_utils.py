import os
import shutil
import aiofiles
from typing import List, Dict, Any
from fastapi import UploadFile, HTTPException
import logging

logger = logging.getLogger(__name__)

class FileManager:
    """Advanced file management utilities without external dependencies"""
    
    def __init__(self, upload_dir: str, temp_dir: str):
        self.upload_dir = upload_dir
        self.temp_dir = temp_dir
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Ensure required directories exist"""
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.temp_dir, exist_ok=True)
        os.makedirs("logs", exist_ok=True)
    
    async def save_uploaded_file(self, file: UploadFile) -> str:
        """Save uploaded file with validation"""
        try:
            # Validate file type using extension (simpler approach)
            filename = file.filename.lower()
            if not (filename.endswith('.pdf') or filename.endswith('.txt')):
                raise HTTPException(400, "Only PDF and TXT files are supported")
            
            # Generate safe filename
            safe_filename = self._generate_safe_filename(file.filename)
            file_path = os.path.join(self.upload_dir, safe_filename)
            
            # Save file
            async with aiofiles.open(file_path, 'wb') as f:
                content = await file.read()
                await f.write(content)
            
            logger.info(f"File saved successfully: {safe_filename}")
            return file_path
            
        except Exception as e:
            logger.error(f"File save error: {e}")
            raise HTTPException(500, f"File upload failed: {str(e)}")
    
    def _generate_safe_filename(self, filename: str) -> str:
        """Generate a safe filename"""
        import uuid
        from datetime import datetime
        import re
        
        name, ext = os.path.splitext(filename)
        safe_name = re.sub(r'[^\w\.-]', '_', name)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = uuid.uuid4().hex[:8]
        
        return f"{safe_name}_{timestamp}_{unique_id}{ext}"
    
    async def cleanup_temp_files(self, file_paths: List[str]):
        """Clean up temporary files"""
        for file_path in file_paths:
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    logger.debug(f"Cleaned up temp file: {file_path}")
            except Exception as e:
                logger.warning(f"Failed to cleanup {file_path}: {e}")
    
    def get_file_info(self, file_path: str) -> Dict[str, Any]:
        """Get comprehensive file information"""
        if not os.path.exists(file_path):
            raise HTTPException(404, "File not found")
        
        stat = os.stat(file_path)
        
        return {
            'filename': os.path.basename(file_path),
            'file_size': stat.st_size,
            'created_time': stat.st_ctime,
            'modified_time': stat.st_mtime,
            'file_path': file_path,
            'file_extension': os.path.splitext(file_path)[1].lower()
        }