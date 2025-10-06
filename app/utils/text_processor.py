import re
import nltk
import string
from typing import List, Dict, Any, Tuple, Set
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
import logging

logger = logging.getLogger(__name__)

class AdvancedTextProcessor:
    """Advanced text processing optimized for scientific space biology documents"""
    
    def __init__(self):
        self.setup_nltk()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.scientific_stop_words = self._get_scientific_stopwords()
        self.nasa_terminology = self._get_nasa_terminology()
    
    def setup_nltk(self):
        """Ensure all required NLTK data is available"""
        required_data = [
            'punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger',
            'maxent_ne_chunker', 'words'
        ]
        
        for data in required_data:
            try:
                nltk.data.find(f'tokenizers/{data}' if data == 'punkt' else f'corpora/{data}')
            except LookupError:
                nltk.download(data)
                logger.info(f"Downloaded NLTK data: {data}")
    
    def sent_tokenize(self, text: str) -> List[str]:
        """Tokenize text into sentences using NLTK"""
        try:
            sentences = sent_tokenize(text)
            return [sentence.strip() for sentence in sentences if sentence.strip()]
        except Exception as e:
            logger.error(f"Sentence tokenization failed: {e}")
            # Fallback: split by common sentence endings
            sentences = re.split(r'[.!?]+', text)
            return [sentence.strip() for sentence in sentences if sentence.strip()]
    
    def _get_scientific_stopwords(self) -> Set[str]:
        """Scientific domain-specific stopwords"""
        scientific_words = {
            'figure', 'table', 'equation', 'method', 'result', 'conclusion',
            'introduction', 'abstract', 'reference', 'cited', 'et', 'al',
            'doi', 'http', 'https', 'www', 'com', 'org', 'edu', 'gov',
            'vol', 'pp', 'chapter', 'section', 'subsection', 'paragraph',
            'however', 'therefore', 'moreover', 'furthermore', 'consequently'
        }
        return scientific_words
    
    def _get_nasa_terminology(self) -> Dict[str, List[str]]:
        """NASA and space biology specific terminology"""
        return {
            "missions": ["artemis", "apollo", "iss", "skylab", "mercury", "gemini"],
            "facilities": ["kennedy", "johnson", "ames", "jet propulsion laboratory", "goddard"],
            "organisms": ["arabidopsis", "drosophila", "c elegans", "mouse", "rat", "zebrafish"],
            "measurements": ["microgravity", "radiation", "gene expression", "protein synthesis"],
            "technologies": ["PCR", "RNA-seq", "mass spectrometry", "flow cytometry"]
        }
    
    def clean_scientific_text(self, text: str) -> str:
        """Comprehensive cleaning of scientific text"""
        if not text or len(text.strip()) == 0:
            return ""
        
        # Remove URLs and email addresses
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove citation patterns [1], [2-5], (Smith et al., 2020)
        text = re.sub(r'\[\d+(?:-\d+)?\]', '', text)
        text = re.sub(r'\([^)]*et al\.?[^)]*\)', '', text)
        
        # Remove special characters but preserve scientific notation
        text = re.sub(r'[^\w\s.,;:!?()\-±%°]', '', text)
        
        # Normalize whitespace
        text = ' '.join(text.split())
        
        return text
    
    def extract_document_sections(self, text: str) -> Dict[str, str]:
        """Extract structured sections from scientific documents"""
        sections = {}
        
        # Common scientific paper sections
        section_patterns = {
            'abstract': r'ABSTRACT\s*(.*?)(?=INTRODUCTION|I\.\s|1\.\s|\n[A-Z]+\n)',
            'introduction': r'INTRODUCTION\s*(.*?)(?=METHOD|MATERIALS|2\.\s)',
            'methods': r'(METHODS?|MATERIALS AND METHODS?)\s*(.*?)(?=RESULTS|3\.\s)',
            'results': r'RESULTS\s*(.*?)(?=DISCUSSION|CONCLUSION|4\.\s)',
            'discussion': r'DISCUSSION\s*(.*?)(?=CONCLUSION|REFERENCES|5\.\s)',
            'conclusion': r'CONCLUSION\s*(.*?)(?=REFERENCES|ACKNOWLEDGEMENTS|6\.\s)'
        }
        
        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                sections[section_name] = self.clean_scientific_text(match.group(1))
        
        return sections
    
    def extract_headings(self, text: str) -> List[Dict[str, Any]]:
        """Extract and classify document headings"""
        headings = []
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            line = line.strip()
            if self._is_scientific_heading(line):
                heading_level = self._determine_heading_level(line)
                heading_type = self._classify_heading_content(line)
                
                headings.append({
                    'text': line,
                    'level': heading_level,
                    'type': heading_type,
                    'position': i,
                    'word_count': len(line.split())
                })
        
        return headings
    
    def _is_scientific_heading(self, text: str) -> bool:
        """Determine if text is a scientific heading"""
        if len(text) < 10 or len(text) > 200:
            return False
        
        # Heading patterns
        patterns = [
            r'^\d+\.\s+[A-Z]',  # 1. INTRODUCTION
            r'^\d+\.\d+\s+',    # 1.1 Background
            r'^[A-Z][A-Z\s]{5,80}[A-Z]$',  # ALL CAPS headings
            r'^(Abstract|Introduction|Methods|Results|Discussion|Conclusion)\s*$'
        ]
        
        return any(re.match(pattern, text, re.IGNORECASE) for pattern in patterns)
    
    def _determine_heading_level(self, text: str) -> int:
        """Determine heading hierarchy level"""
        if re.match(r'^\d+\.\s+', text):
            return 1
        elif re.match(r'^\d+\.\d+\s+', text):
            return 2
        elif re.match(r'^\d+\.\d+\.\d+\s+', text):
            return 3
        else:
            return 4
    
    def _classify_heading_content(self, text: str) -> str:
        """Classify heading content type"""
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['method', 'material', 'experiment']):
            return 'methodology'
        elif any(word in text_lower for word in ['result', 'finding', 'data']):
            return 'results'
        elif any(word in text_lower for word in ['discussion', 'conclusion', 'summary']):
            return 'discussion'
        elif any(word in text_lower for word in ['introduction', 'background']):
            return 'introduction'
        else:
            return 'other'
    
    def extract_key_phrases(self, text: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """Extract key phrases with relevance scores"""
        sentences = self.sent_tokenize(text)
        words = word_tokenize(text.lower())
        
        # Filter and lemmatize words
        filtered_words = [
            self.lemmatizer.lemmatize(word) for word in words
            if (word not in self.stop_words and 
                word not in self.scientific_stop_words and
                word not in string.punctuation and
                len(word) > 2 and
                word.isalpha())
        ]
        
        # Calculate word frequencies with NASA bonus
        word_freq = nltk.FreqDist(filtered_words)
        
        # Apply NASA terminology boost
        scored_phrases = []
        for word, freq in word_freq.most_common(top_k * 2):
            score = freq
            # Boost NASA-relevant terms
            for category, terms in self.nasa_terminology.items():
                if word in terms:
                    score *= 2.0  # Double score for NASA terms
                    break
            
            scored_phrases.append((word, score))
        
        # Sort by score and return top_k
        scored_phrases.sort(key=lambda x: x[1], reverse=True)
        return scored_phrases[:top_k]
    
    def calculate_readability_metrics(self, text: str) -> Dict[str, float]:
        """Calculate advanced readability and complexity metrics"""
        sentences = self.sent_tokenize(text)
        words = word_tokenize(text)
        
        if not sentences or not words:
            return {}
        
        # Basic metrics
        avg_sentence_length = len(words) / len(sentences)
        avg_word_length = sum(len(word) for word in words) / len(words)
        
        # Vocabulary richness
        unique_words = set(words)
        lexical_diversity = len(unique_words) / len(words)
        
        # Scientific complexity (simplified)
        scientific_terms = sum(1 for word in words if word in self.scientific_stop_words)
        scientific_density = scientific_terms / len(words)
        
        return {
            'avg_sentence_length': avg_sentence_length,
            'avg_word_length': avg_word_length,
            'lexical_diversity': lexical_diversity,
            'scientific_density': scientific_density,
            'sentence_count': len(sentences),
            'word_count': len(words),
            'unique_word_count': len(unique_words)
        }