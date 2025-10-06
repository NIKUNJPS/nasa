import PyPDF2
import pdfplumber
import os
import re
import logging
from typing import Dict, List, Any, Optional
from fastapi import UploadFile, HTTPException
import aiofiles
from app.utils.text_processor import AdvancedTextProcessor
from app.utils.file_utils import FileManager

logger = logging.getLogger(__name__)

class AdvancedPDFProcessor:
    """Advanced PDF processing with comprehensive scientific document analysis"""
    
    def __init__(self):
        self.text_processor = AdvancedTextProcessor()
        self.file_manager = FileManager("uploads", "temp")
    
    async def process_uploaded_file(self, file: UploadFile) -> Dict[str, Any]:
        """Process uploaded PDF with comprehensive analysis"""
        try:
            logger.info(f"Processing PDF: {file.filename}")
            
            # Save file temporarily
            file_path = await self.file_manager.save_uploaded_file(file)
            
            try:
                # Extract comprehensive content
                result = await self._extract_comprehensive_content(file_path)
                
                # Enhanced metadata extraction
                result['enhanced_metadata'] = self._extract_enhanced_metadata(result)
                
                logger.info(f"PDF processing completed: {file.filename}")
                return result
                
            finally:
                # Cleanup temporary file
                await self.file_manager.cleanup_temp_files([file_path])
            
        except Exception as e:
            logger.error(f"PDF processing error for {file.filename}: {e}")
            raise HTTPException(500, f"PDF processing failed: {str(e)}")
    
    async def _extract_comprehensive_content(self, file_path: str) -> Dict[str, Any]:
        """Extract comprehensive content from PDF with error handling"""
        try:
            with pdfplumber.open(file_path) as pdf:
                full_text = ""
                page_contents = []
                figures = []
                tables = []
                
                for page_num, page in enumerate(pdf.pages):
                    try:
                        # Extract text
                        page_text = page.extract_text() or ""
                        full_text += page_text + "\n"
                        
                        # Extract page-level metadata with safe bbox access
                        page_info = {
                            'page_number': page_num + 1,
                            'content': page_text,
                            'word_count': len(page_text.split()),
                            'char_count': len(page_text),
                        }
                        
                        # Safely access bbox if available
                        try:
                            if hasattr(page, 'bbox'):
                                page_info['bbox'] = page.bbox
                        except:
                            page_info['bbox'] = None
                            
                        page_contents.append(page_info)
                        
                        # Extract figures (simplified)
                        try:
                            if hasattr(page, 'images') and page.images:
                                for img in page.images:
                                    figure_info = {
                                        'page': page_num + 1,
                                    }
                                    # Safely access image properties
                                    try:
                                        if 'bbox' in img:
                                            figure_info['bbox'] = img['bbox']
                                        if 'width' in img and 'height' in img:
                                            figure_info['size'] = (img['width'], img['height'])
                                    except:
                                        pass
                                    figures.append(figure_info)
                        except Exception as e:
                            logger.debug(f"Figure extraction failed on page {page_num}: {e}")
                        
                        # Extract tables
                        try:
                            page_tables = page.extract_tables()
                            for table_num, table in enumerate(page_tables):
                                if table and any(any(cell for cell in row) for row in table):
                                    tables.append({
                                        'page': page_num + 1,
                                        'table_number': table_num + 1,
                                        'rows': len(table),
                                        'columns': len(table[0]) if table else 0
                                    })
                        except Exception as e:
                            logger.debug(f"Table extraction failed on page {page_num}: {e}")
                            
                    except Exception as page_error:
                        logger.warning(f"Error processing page {page_num}: {page_error}")
                        # Continue with next page even if one page fails
                        continue
                
                # Advanced text processing
                cleaned_text = self.text_processor.clean_scientific_text(full_text)
                sections = self.text_processor.extract_document_sections(full_text)
                headings = self.text_processor.extract_headings(full_text)
                key_phrases = self.text_processor.extract_key_phrases(cleaned_text)
                readability = self.text_processor.calculate_readability_metrics(cleaned_text)
                
                # Extract metadata from PDF
                metadata = self._extract_pdf_metadata(pdf, full_text)
                
                return {
                    'raw_text': full_text,
                    'cleaned_text': cleaned_text,
                    'sections': sections,
                    'headings': headings,
                    'key_phrases': key_phrases,
                    'readability_metrics': readability,
                    'metadata': metadata,
                    'page_contents': page_contents,
                    'figures': figures,
                    'tables': tables,
                    'page_count': len(pdf.pages),
                    'total_length': len(cleaned_text),
                    'processing_summary': {
                        'text_extraction': 'success',
                        'section_parsing': 'success' if sections else 'partial',
                        'metadata_extraction': 'success' if metadata else 'partial'
                    }
                }
                
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            # Fallback to basic PyPDF2 extraction
            return await self._fallback_pdf_extraction(file_path)
    
    async def _fallback_pdf_extraction(self, file_path: str) -> Dict[str, Any]:
        """Fallback PDF extraction using PyPDF2 when pdfplumber fails"""
        try:
            logger.info("Using fallback PDF extraction with PyPDF2")
            
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                full_text = ""
                page_contents = []
                
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text() or ""
                    full_text += page_text + "\n"
                    
                    page_contents.append({
                        'page_number': page_num + 1,
                        'content': page_text,
                        'word_count': len(page_text.split()),
                        'char_count': len(page_text)
                    })
                
                # Basic text processing
                cleaned_text = self.text_processor.clean_scientific_text(full_text)
                sections = self.text_processor.extract_document_sections(full_text)
                headings = self.text_processor.extract_headings(full_text)
                key_phrases = self.text_processor.extract_key_phrases(cleaned_text)
                readability = self.text_processor.calculate_readability_metrics(cleaned_text)
                
                metadata = self._extract_basic_metadata(full_text)
                
                return {
                    'raw_text': full_text,
                    'cleaned_text': cleaned_text,
                    'sections': sections,
                    'headings': headings,
                    'key_phrases': key_phrases,
                    'readability_metrics': readability,
                    'metadata': metadata,
                    'page_contents': page_contents,
                    'figures': [],
                    'tables': [],
                    'page_count': len(pdf_reader.pages),
                    'total_length': len(cleaned_text),
                    'processing_summary': {
                        'text_extraction': 'fallback_success',
                        'section_parsing': 'success' if sections else 'partial',
                        'metadata_extraction': 'basic'
                    }
                }
                
        except Exception as e:
            logger.error(f"Fallback PDF extraction also failed: {e}")
            raise HTTPException(500, f"PDF content extraction failed with all methods: {str(e)}")
    
    def _extract_pdf_metadata(self, pdf, text: str) -> Dict[str, Any]:
        """Extract comprehensive PDF metadata"""
        metadata = {
            'document_info': {},
            'content_analysis': {},
            'scientific_context': {}
        }
        
        try:
            # PDF metadata
            if hasattr(pdf, 'metadata') and pdf.metadata:
                metadata['document_info'] = {
                    'title': pdf.metadata.get('Title', ''),
                    'author': pdf.metadata.get('Author', ''),
                    'creator': pdf.metadata.get('Creator', ''),
                    'producer': pdf.metadata.get('Producer', ''),
                    'creation_date': pdf.metadata.get('CreationDate', ''),
                    'modification_date': pdf.metadata.get('ModDate', '')
                }
            
            # Content-based metadata extraction
            lines = text.split('\n')
            metadata['content_analysis'] = {
                'title': self._extract_title(lines),
                'authors': self._extract_authors(lines),
                'abstract': self._extract_abstract(text),
                'keywords': self._extract_keywords(text),
                'references_count': self._count_references(text),
                'publication_year': self._extract_publication_year(text)
            }
            
            # Scientific context
            metadata['scientific_context'] = self._analyze_scientific_context(text)
            
        except Exception as e:
            logger.warning(f"Metadata extraction warning: {e}")
        
        return metadata
    
    def _extract_basic_metadata(self, text: str) -> Dict[str, Any]:
        """Extract basic metadata when advanced extraction fails"""
        lines = text.split('\n')
        
        return {
            'document_info': {},
            'content_analysis': {
                'title': self._extract_title(lines),
                'authors': self._extract_authors(lines),
                'abstract': self._extract_abstract(text),
                'keywords': self._extract_keywords(text),
                'references_count': self._count_references(text),
                'publication_year': self._extract_publication_year(text)
            },
            'scientific_context': self._analyze_scientific_context(text)
        }
    
    def _extract_title(self, lines: List[str]) -> str:
        """Extract document title using multiple heuristics"""
        for i, line in enumerate(lines[:15]):
            line = line.strip()
            if (20 <= len(line) <= 200 and
                not line.islower() and
                not any(section in line.lower() for section in 
                       ['abstract', 'introduction', 'keywords', 'references']) and
                line[0].isupper() and
                not line.endswith('.') and
                sum(1 for c in line if c.isupper()) / len(line) < 0.5):
                return line
        return ""
    
    def _extract_authors(self, lines: List[str]) -> List[str]:
        """Extract author names with affiliation detection"""
        authors = []
        for i, line in enumerate(lines[:20]):
            line = line.strip()
            # Author line patterns
            if (',' in line and 
                any(indicator in line.lower() for indicator in 
                   ['university', 'institute', 'college', 'nasa', 'center', 'laboratory'])):
                
                # Extract author names before affiliation
                author_part = line.split(',')[0]
                # Split multiple authors
                for author in author_part.split(' and '):
                    author = author.strip()
                    if author and len(author) > 3:
                        authors.append(author)
        
        return list(set(authors))[:8]  # Deduplicate and limit
    
    def _extract_abstract(self, text: str) -> str:
        """Extract abstract with high precision"""
        abstract_patterns = [
            r'ABSTRACT\s*[:\-\n]*(.*?)(?=INTRODUCTION|I\.\s|1\.\s|\n\s*\n[A-Z])',
            r'Abstract\s*[:\-\n]*(.*?)(?=Introduction|1\.|2\.|\n\s*\n\s*[A-Z])',
            r'Summary\s*[:\-\n]*(.*?)(?=Introduction|Background|\n\s*\n\s*[A-Z])'
        ]
        
        for pattern in abstract_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                abstract = match.group(1).strip()
                # Clean and limit length
                abstract = re.sub(r'\s+', ' ', abstract)
                return abstract[:1000]  # Reasonable limit
        
        return ""
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords section"""
        keyword_patterns = [
            r'Keywords?:\s*([^\n]+)',
            r'KEYWORDS?:\s*([^\n]+)',
            r'Index Terms:\s*([^\n]+)'
        ]
        
        for pattern in keyword_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                keywords_text = match.group(1)
                # Split by common separators
                keywords = re.split(r'[;,]', keywords_text)
                return [kw.strip() for kw in keywords if kw.strip()][:10]
        
        return []
    
    def _count_references(self, text: str) -> int:
        """Count references using multiple methods"""
        # Method 1: Reference section
        ref_section = re.search(r'REFERENCES\s*(.*?)$', text, re.IGNORECASE | re.DOTALL)
        if ref_section:
            ref_text = ref_section.group(1)
            return len(re.findall(r'\[\d+\]', ref_text))
        
        # Method 2: Citation patterns
        citations = re.findall(r'\[\d+(?:-\d+)?\]', text)
        return len(set(citations))
    
    def _extract_publication_year(self, text: str) -> Optional[int]:
        """Extract publication year"""
        year_patterns = [
            r'\b(19|20)\d{2}\b',  # Years 1900-2099
            r'©\s*(19|20)\d{2}',
            r'Copyright\s*(19|20)\d{2}'
        ]
        
        for pattern in year_patterns:
            matches = re.findall(pattern, text)
            if matches:
                # Return the most recent year
                years = [int(match[0] + match[1]) for match in matches if len(match[1]) == 2]
                if years:
                    return max(years)
        
        return None
    
    def _analyze_scientific_context(self, text: str) -> Dict[str, Any]:
        """Analyze scientific context and NASA relevance"""
        text_lower = text.lower()
        
        # NASA mission relevance
        mission_indicators = {
            'artemis': ['artemis', 'lunar', 'moon base', 'gateway'],
            'iss': ['international space station', 'iss', 'microgravity', 'orbital'],
            'mars': ['mars', 'martian', 'red planet', 'perseverance'],
            'space_biology': ['space biology', 'astrobiology', 'exobiology']
        }
        
        relevant_missions = []
        for mission, indicators in mission_indicators.items():
            if any(indicator in text_lower for indicator in indicators):
                relevant_missions.append(mission)
        
        # Research area detection
        research_areas = {
            'plant_studies': ['plant', 'crop', 'photosynthesis', 'growth chamber'],
            'microbial_studies': ['microbe', 'bacteria', 'fungi', 'microorganism'],
            'human_biology': ['human', 'astronaut', 'health', 'physiology'],
            'animal_studies': ['mouse', 'rat', 'drosophila', 'zebrafish'],
            'molecular_biology': ['gene', 'protein', 'DNA', 'RNA', 'expression']
        }
        
        detected_areas = []
        for area, terms in research_areas.items():
            if any(term in text_lower for term in terms):
                detected_areas.append(area)
        
        return {
            'relevant_missions': relevant_missions,
            'research_areas': detected_areas,
            'has_experimental_data': any(term in text_lower for term in 
                                       ['experiment', 'study', 'trial', 'investigation']),
            'has_statistical_analysis': any(term in text_lower for term in 
                                          ['p-value', 'significant', 'statistical', 'variance'])
        }
    
    def _extract_enhanced_metadata(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Extract enhanced metadata from processing results"""
        text = result.get('cleaned_text', '')
        sections = result.get('sections', {})
        
        return {
            'section_completeness': {
                'has_abstract': 'abstract' in sections and len(sections['abstract']) > 50,
                'has_introduction': 'introduction' in sections,
                'has_methods': 'methods' in sections,
                'has_results': 'results' in sections,
                'has_discussion': 'discussion' in sections,
                'has_conclusion': 'conclusion' in sections
            },
            'content_quality': {
                'text_quality': 'high' if len(text) > 1000 else 'medium' if len(text) > 200 else 'low',
                'structure_quality': 'high' if len(result.get('headings', [])) > 3 else 'medium',
                'completeness_score': sum(1 for section in sections.values() if len(section) > 100) / 6
            },
            'research_indicators': {
                'is_empirical': any(section in sections for section in ['methods', 'results']),
                'is_review': 'abstract' in sections and 'introduction' in sections and 'conclusion' in sections,
                'has_data': any(table['rows'] > 1 for table in result.get('tables', [])),
                'has_figures': len(result.get('figures', [])) > 0
            }
        }