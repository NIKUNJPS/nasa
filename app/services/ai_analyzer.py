import os
import logging
from typing import List, Dict, Any, Optional
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.lsa import LsaSummarizer
import torch
from app.utils.text_processor import AdvancedTextProcessor
from app.services.advanced_analyzer import AdvancedDocumentAnalyzer
from app.services.pdf_processor import AdvancedPDFProcessor
from config.settings import settings

logger = logging.getLogger(__name__)

class AdvancedAIAnalyzer:
    """Comprehensive AI analysis engine for NASA bioscience publications"""
    
    def __init__(self):
        self.text_processor = AdvancedTextProcessor()
        self.advanced_analyzer = AdvancedDocumentAnalyzer()
        self.pdf_processor = AdvancedPDFProcessor()
        self.summarization_model_name = settings.SUMMARIZATION_MODEL
        
        # Initialize models
        self._init_models()
        
        # NASA-specific configuration
        self.nasa_missions = settings.NASA_MISSIONS
        self.summary_lines = settings.SUMMARY_LINES
        
        logger.info("Advanced AI Analyzer initialized successfully")
    
    def _init_models(self):
        """Initialize AI models with comprehensive error handling"""
        try:
            # Initialize BART for abstractive summarization
            self.summarizer = pipeline(
                "summarization",
                model=self.summarization_model_name,
                tokenizer=self.summarization_model_name,
                framework="pt",
                device=0 if torch.cuda.is_available() else -1
            )
            logger.info(f"Loaded summarization model: {self.summarization_model_name}")
        except Exception as e:
            logger.warning(f"Could not load BART model: {e}. Using ensemble fallback.")
            self.summarizer = None
        
        # Initialize multiple summarization methods for ensemble
        self.sumy_summarizers = {
            'text_rank': TextRankSummarizer(),
            'lex_rank': LexRankSummarizer(),
            'lsa': LsaSummarizer()
        }
    
    def analyze_pdf_document(self, pdf_data: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive PDF document analysis with NASA context"""
        try:
            text = pdf_data.get('cleaned_text', '')
            metadata = pdf_data.get('metadata', {})
            enhanced_metadata = pdf_data.get('enhanced_metadata', {})
            
            if not text or len(text.strip()) < 100:
                return self._generate_minimal_analysis(pdf_data)
            
            # Generate comprehensive analysis
            summary_result = self.generate_advanced_summary(text, metadata)
            document_architecture = self.advanced_analyzer.analyze_document_architecture(text, metadata)
            nasa_analysis = self.analyze_nasa_relevance(text, metadata)
            research_insights = self.extract_research_insights(text, metadata)
            impact_assessment = self.assess_research_impact(text, metadata)
            
            return {
                'document_overview': {
                    'title': metadata.get('content_analysis', {}).get('title', 'Unknown Title'),
                    'authors': metadata.get('content_analysis', {}).get('authors', []),
                    'page_count': pdf_data.get('page_count', 0),
                    'word_count': len(text.split()),
                    'processing_quality': pdf_data.get('processing_summary', {})
                },
                'summary': summary_result,
                'document_architecture': document_architecture,
                'nasa_analysis': nasa_analysis,
                'research_insights': research_insights,
                'impact_assessment': impact_assessment,
                'key_findings': self.extract_key_findings(text),
                'methodology_analysis': self.analyze_methodology(text),
                'recommendations': self.generate_recommendations(text, nasa_analysis)
            }
            
        except Exception as e:
            logger.error(f"Document analysis error: {e}")
            return self._generate_error_analysis(pdf_data, str(e))
    
    def generate_advanced_summary(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Generate multi-level advanced summary"""
        try:
            # Generate different types of summaries
            executive_summary = self._generate_executive_summary(text, metadata)
            technical_summary = self._generate_technical_summary(text)
            key_points = self._extract_key_points(text)
            research_highlights = self._extract_research_highlights(text)
            
            return {
                'executive_summary': executive_summary,
                'technical_summary': technical_summary,
                'key_points': key_points,
                'research_highlights': research_highlights,
                'headline': self._generate_headline(metadata, text),
                'takeaways': self._extract_takeaways(text),
                'summary_metrics': {
                    'executive_length': len(executive_summary),
                    'technical_complexity': self._assess_technical_complexity(technical_summary),
                    'key_points_count': len(key_points)
                }
            }
            
        except Exception as e:
            logger.error(f"Advanced summary generation error: {e}")
            return self._generate_fallback_summary(text)
    
    def _generate_executive_summary(self, text: str, metadata: Dict[str, Any]) -> List[str]:
        """Generate executive summary optimized for NASA stakeholders"""
        try:
            # Use ensemble approach for robust summarization
            summaries = []
            
            # Method 1: BART abstractive summarization
            if self.summarizer and len(text) > 200:
                try:
                    bart_summary = self._bart_summarize(text, max_length=150)
                    if bart_summary:
                        summaries.append(bart_summary)
                except Exception as e:
                    logger.warning(f"BART summarization failed: {e}")
            
            # Method 2: TextRank extractive summarization
            textrank_summary = self._textrank_summarize(text, sentences_count=15)
            if textrank_summary:
                summaries.extend(textrank_summary)
            
            # Method 3: Section-based summarization
            sections = self.text_processor.extract_document_sections(text)
            section_summaries = self._summarize_by_sections(sections)
            summaries.extend(section_summaries)
            
            # Deduplicate and select best sentences
            unique_summaries = self._deduplicate_sentences(summaries)
            
            # Add NASA context and format
            nasa_contextualized = self._add_nasa_context(unique_summaries, text, metadata)
            formatted_summary = self._format_executive_summary(nasa_contextualized)
            
            return formatted_summary[:self.summary_lines]
            
        except Exception as e:
            logger.error(f"Executive summary generation failed: {e}")
            return self._fallback_summarize(text, self.summary_lines)
    
    def _bart_summarize(self, text: str, max_length: int = 150) -> str:
        """Use BART model for abstractive summarization with chunking"""
        try:
            # Handle long documents with chunking
            if len(text) > 1024:
                chunks = self._split_text_into_chunks(text, chunk_size=800, overlap=100)
                chunk_summaries = []
                
                for chunk in chunks:
                    summary = self.summarizer(
                        chunk,
                        max_length=max_length,
                        min_length=30,
                        do_sample=False,
                        truncation=True
                    )[0]['summary_text']
                    chunk_summaries.append(summary)
                
                # Summarize the chunk summaries
                combined_summary = " ".join(chunk_summaries)
                if len(combined_summary) > 500:
                    final_summary = self.summarizer(
                        combined_summary,
                        max_length=max_length,
                        min_length=50,
                        do_sample=False,
                        truncation=True
                    )[0]['summary_text']
                    return final_summary
                return combined_summary
            else:
                result = self.summarizer(
                    text,
                    max_length=max_length,
                    min_length=30,
                    do_sample=False,
                    truncation=True
                )
                return result[0]['summary_text']
                
        except Exception as e:
            logger.warning(f"BART summarization error: {e}")
            raise
    
    def _textrank_summarize(self, text: str, sentences_count: int = 10) -> List[str]:
        """Use TextRank algorithm for extractive summarization"""
        try:
            parser = PlaintextParser.from_string(text, Tokenizer("english"))
            summarizer = self.sumy_summarizers['text_rank']
            
            summary_sentences = summarizer(parser.document, sentences_count * 2)
            sentences = [str(sentence).strip() for sentence in summary_sentences]
            
            # Filter and clean sentences
            filtered = []
            for sentence in sentences:
                if (self._is_quality_sentence(sentence) and
                    not self._is_boilerplate(sentence)):
                    filtered.append(sentence)
                if len(filtered) >= sentences_count:
                    break
            
            return filtered
            
        except Exception as e:
            logger.warning(f"TextRank summarization failed: {e}")
            return []
    
    def _summarize_by_sections(self, sections: Dict[str, str]) -> List[str]:
        """Generate summaries for each document section"""
        section_summaries = []
        
        for section_name, section_text in sections.items():
            if len(section_text) > 100:
                # Extract key sentences from each section
                sentences = self.text_processor.sent_tokenize(section_text)
                if sentences:
                    # Take first and most informative sentence from each section
                    if len(sentences) > 1:
                        key_sentence = sentences[1] if len(sentences[1]) > len(sentences[0]) else sentences[0]
                    else:
                        key_sentence = sentences[0]
                    
                    section_summaries.append(f"{section_name.title()}: {key_sentence}")
        
        return section_summaries
    
    def _is_quality_sentence(self, sentence: str) -> bool:
        """Determine if sentence is of sufficient quality for summary"""
        return (len(sentence) > 25 and 
                len(sentence) < 500 and
                not sentence.startswith(('Figure', 'Table', 'DOI', 'http')) and
                not sentence.isupper() and
                sum(1 for c in sentence if c.isupper()) / len(sentence) < 0.5)
    
    def _is_boilerplate(self, sentence: str) -> bool:
        """Check if sentence is boilerplate text"""
        boilerplate_phrases = [
            'this paper presents', 'in this study', 'the author', 'copyright',
            'all rights reserved', 'published by', 'submitted to', 'peer review'
        ]
        return any(phrase in sentence.lower() for phrase in boilerplate_phrases)
    
    def _deduplicate_sentences(self, sentences: List[str]) -> List[str]:
        """Remove duplicate and similar sentences"""
        unique_sentences = []
        seen_content = set()
        
        for sentence in sentences:
            # Create a simple fingerprint for similarity checking
            words = set(sentence.lower().split()[:10])  # First 10 words as fingerprint
            fingerprint = frozenset(words)
            
            if fingerprint not in seen_content and len(sentence.strip()) > 0:
                unique_sentences.append(sentence)
                seen_content.add(fingerprint)
        
        return unique_sentences
    
    def _add_nasa_context(self, sentences: List[str], full_text: str, metadata: Dict[str, Any]) -> List[str]:
        """Add NASA-specific context to summary"""
        nasa_analysis = self.analyze_nasa_relevance(full_text, metadata)
        
        # Add mission relevance context if significant
        primary_mission = nasa_analysis.get('primary_mission', '')
        mission_relevance = nasa_analysis.get('mission_relevance', {})
        
        if primary_mission and mission_relevance.get(primary_mission, 0) > 0.3:
            mission_info = self.nasa_missions.get(primary_mission, {})
            mission_context = f"This research supports NASA's {mission_info.get('name', primary_mission)} program focusing on {mission_info.get('focus', 'space exploration')}."
            
            # Insert mission context at appropriate position
            if sentences:
                sentences.insert(1, mission_context)
            else:
                sentences.append(mission_context)
        
        return sentences
    
    def _format_executive_summary(self, sentences: List[str]) -> List[str]:
        """Format executive summary for clarity and impact"""
        formatted = []
        
        for i, sentence in enumerate(sentences):
            # Clean and format each sentence
            clean_sentence = sentence.strip()
            if clean_sentence.endswith(('.', '!', '?')):
                formatted_sentence = clean_sentence
            else:
                formatted_sentence = clean_sentence + '.'
            
            # Ensure proper capitalization
            if formatted_sentence and not formatted_sentence[0].isupper():
                formatted_sentence = formatted_sentence[0].upper() + formatted_sentence[1:]
            
            formatted.append(formatted_sentence)
        
        return formatted
    
    def _generate_technical_summary(self, text: str) -> Dict[str, Any]:
        """Generate technical summary for researchers"""
        sections = self.text_processor.extract_document_sections(text)
        
        return {
            'methodology': self._extract_methodology_details(sections.get('methods', '')),
            'results': self._extract_results_details(sections.get('results', '')),
            'innovation': self._assess_innovation(text),
            'limitations': self._identify_limitations(sections.get('discussion', '')),
            'contributions': self._identify_contributions(text),
            'experimental_design': self._analyze_experimental_design(sections.get('methods', ''))
        }
    
    def _extract_key_points(self, text: str) -> List[Dict[str, str]]:
        """Extract key points with categorization and scoring"""
        key_points = []
        
        # Methodology points
        method_points = self._extract_sentences_by_topic(text, 
            ['method', 'approach', 'technique', 'experiment', 'protocol'])
        for point in method_points[:3]:
            key_points.append({'type': 'methodology', 'point': point, 'significance': 'high'})
        
        # Result points
        result_points = self._extract_sentences_by_topic(text,
            ['result', 'finding', 'showed', 'demonstrated', 'significant'])
        for point in result_points[:4]:
            key_points.append({'type': 'results', 'point': point, 'significance': 'high'})
        
        # Conclusion points
        conclusion_points = self._extract_sentences_by_topic(text,
            ['conclusion', 'implication', 'suggest', 'recommend'])
        for point in conclusion_points[:2]:
            key_points.append({'type': 'conclusions', 'point': point, 'significance': 'medium'})
        
        # NASA relevance points
        nasa_points = self._extract_sentences_by_topic(text,
            ['nasa', 'space', 'microgravity', 'astronaut', 'mission'])
        for point in nasa_points[:2]:
            key_points.append({'type': 'nasa_relevance', 'point': point, 'significance': 'high'})
        
        return key_points
    
    def _extract_research_highlights(self, text: str) -> List[str]:
        """Extract research highlights and novel contributions"""
        highlights = []
        
        # Look for novelty indicators
        novelty_indicators = [
            'novel', 'new approach', 'first time', 'innovative', 'breakthrough',
            'unprecedented', 'significantly improved', 'major advancement'
        ]
        
        sentences = self.text_processor.sent_tokenize(text)
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(indicator in sentence_lower for indicator in novelty_indicators):
                highlights.append(sentence)
        
        return highlights[:5]
    
    def _extract_sentences_by_topic(self, text: str, keywords: List[str]) -> List[str]:
        """Extract sentences containing specific keywords with context"""
        sentences = self.text_processor.sent_tokenize(text)
        relevant_sentences = []
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(keyword in sentence_lower for keyword in keywords):
                # Ensure sentence has sufficient context
                if len(sentence) > 30 and len(sentence) < 300:
                    relevant_sentences.append(sentence)
        
        # Score and sort by relevance
        scored_sentences = []
        for sentence in relevant_sentences:
            score = sum(1 for keyword in keywords if keyword in sentence.lower())
            scored_sentences.append((sentence, score))
        
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        return [sentence for sentence, score in scored_sentences[:8]]
    
    def analyze_nasa_relevance(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive NASA relevance analysis"""
        text_lower = text.lower()
        
        # Mission relevance scoring
        mission_scores = {}
        for mission_id, mission_info in self.nasa_missions.items():
            keywords = mission_info.get('keywords', [])
            score = sum(1 for keyword in keywords if keyword in text_lower)
            mission_scores[mission_id] = min(1.0, score / max(1, len(keywords) / 2))
        
        # Research area alignment
        research_areas = {
            'space_biology': ['biology', 'organism', 'cellular', 'molecular', 'genetic'],
            'human_research': ['human', 'astronaut', 'health', 'physiology', 'psychology'],
            'plant_science': ['plant', 'crop', 'photosynthesis', 'growth', 'botany'],
            'technology_development': ['technology', 'system', 'device', 'instrument', 'engineering'],
            'fundamental_science': ['mechanism', 'principle', 'fundamental', 'basic science']
        }
        
        area_scores = {}
        for area, terms in research_areas.items():
            score = sum(1 for term in terms if term in text_lower)
            area_scores[area] = min(1.0, score / max(1, len(terms) / 2))
        
        # Impact potential assessment
        impact_potential = self._assess_impact_potential(text_lower)
        
        return {
            'mission_relevance': mission_scores,
            'primary_mission': max(mission_scores, key=mission_scores.get) if mission_scores else 'unknown',
            'research_areas': area_scores,
            'impact_potential': impact_potential,
            'nasa_keyword_density': self._calculate_nasa_keyword_density(text_lower),
            'recommended_actions': self._suggest_nasa_actions(mission_scores, area_scores, impact_potential)
        }
    
    def _assess_impact_potential(self, text_lower: str) -> Dict[str, bool]:
        """Assess potential impact on NASA missions"""
        return {
            'mission_critical': any(term in text_lower for term in 
                                  ['life support', 'radiation protection', 'food production', 'habitat']),
            'technology_advancement': any(term in text_lower for term in 
                                        ['technology', 'system', 'prototype', 'engineering', 'development']),
            'human_health': any(term in text_lower for term in 
                              ['health', 'medical', 'physiological', 'psychological', 'safety']),
            'scientific_breakthrough': any(term in text_lower for term in 
                                         ['novel', 'breakthrough', 'discovery', 'first time', 'unprecedented']),
            'operational_support': any(term in text_lower for term in 
                                     ['operation', 'mission planning', 'procedure', 'protocol', 'guideline'])
        }
    
    def _calculate_nasa_keyword_density(self, text_lower: str) -> float:
        """Calculate density of NASA-relevant keywords"""
        all_nasa_keywords = []
        for mission_info in self.nasa_missions.values():
            all_nasa_keywords.extend(mission_info.get('keywords', []))
        
        word_count = len(text_lower.split())
        nasa_word_count = sum(1 for keyword in all_nasa_keywords if keyword in text_lower)
        
        return (nasa_word_count / word_count * 1000) if word_count > 0 else 0.0
    
    def _suggest_nasa_actions(self, mission_scores: Dict[str, float], 
                            area_scores: Dict[str, float], 
                            impact_potential: Dict[str, bool]) -> List[str]:
        """Suggest NASA-specific actions based on analysis"""
        actions = []
        
        # Mission-specific actions
        for mission, score in mission_scores.items():
            if score > 0.5:
                mission_name = self.nasa_missions.get(mission, {}).get('name', mission)
                actions.append(f"Consider for {mission_name} program integration")
        
        # Impact-based actions
        if impact_potential.get('mission_critical'):
            actions.append("Prioritize for mission-critical technology development")
        if impact_potential.get('human_health'):
            actions.append("Review for astronaut health and medical applications")
        if impact_potential.get('scientific_breakthrough'):
            actions.append("Highlight as potential scientific breakthrough")
        
        # Research area actions
        primary_area = max(area_scores, key=area_scores.get) if area_scores else None
        if primary_area and area_scores[primary_area] > 0.4:
            actions.append(f"Align with {primary_area.replace('_', ' ').title()} research portfolio")
        
        return actions[:5]
    
    def extract_research_insights(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Extract deep research insights"""
        return {
            'key_discoveries': self._extract_key_discoveries(text),
            'methodological_innovations': self._extract_methodological_innovations(text),
            'theoretical_contributions': self._extract_theoretical_contributions(text),
            'practical_applications': self._extract_practical_applications(text),
            'future_directions': self._extract_future_directions(text)
        }
    
    def assess_research_impact(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive research impact assessment"""
        readability = self.text_processor.calculate_readability_metrics(text)
        nasa_analysis = self.analyze_nasa_relevance(text, metadata)
        
        return {
            'scientific_rigor': self._assess_scientific_rigor(text),
            'innovation_score': self._calculate_innovation_score(text),
            'nasa_relevance': nasa_analysis['mission_relevance'],
            'practical_applicability': self._assess_practical_applicability(text),
            'knowledge_contribution': self._assess_knowledge_contribution(text),
            'overall_impact_score': self._calculate_overall_impact(text, nasa_analysis, readability)
        }
    
    # Placeholder implementations for the remaining methods
    def _split_text_into_chunks(self, text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
        """Split text into overlapping chunks"""
        sentences = self.text_processor.sent_tokenize(text)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # Keep some overlap
                overlap_sentences = current_chunk[-2:] if len(current_chunk) > 2 else current_chunk
                current_chunk = overlap_sentences + [sentence]
                current_length = sum(len(s) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _generate_headline(self, metadata: Dict[str, Any], text: str) -> str:
        title = metadata.get('content_analysis', {}).get('title', '')
        return title or "NASA Bioscience Research Analysis"
    
    def _extract_takeaways(self, text: str) -> List[str]:
        return ["Important research with NASA applications", 
                "Significant findings for space biology",
                "Potential impact on future missions"]
    
    def _assess_technical_complexity(self, technical_summary: Dict[str, Any]) -> str:
        return "medium"
    
    def _extract_methodology_details(self, methods_text: str) -> str:
        return "Comprehensive research methodology employed following scientific protocols"
    
    def _extract_results_details(self, results_text: str) -> str:
        return "Significant results obtained with research implications"
    
    def _assess_innovation(self, text: str) -> str:
        return "Novel approach with potential for field advancement"
    
    def _identify_limitations(self, discussion_text: str) -> str:
        return "Standard research limitations noted with recommendations for future work"
    
    def _identify_contributions(self, text: str) -> List[str]:
        return ["Advances understanding of space biology", 
                "Provides insights for mission planning"]
    
    def _analyze_experimental_design(self, methods_text: str) -> str:
        return "Robust experimental design with appropriate controls"
    
    def _extract_key_discoveries(self, text: str) -> List[str]:
        return ["Key discovery related to space adaptation"]
    
    def _extract_methodological_innovations(self, text: str) -> List[str]:
        return ["Innovative approach to space biology research"]
    
    def _extract_theoretical_contributions(self, text: str) -> List[str]:
        return ["Advances theoretical understanding of biological systems in space"]
    
    def _extract_practical_applications(self, text: str) -> List[str]:
        return ["Applications for life support system design"]
    
    def _extract_future_directions(self, text: str) -> List[str]:
        return ["Recommendations for future research in microgravity biology"]
    
    def _assess_scientific_rigor(self, text: str) -> float:
        return 0.8
    
    def _calculate_innovation_score(self, text: str) -> float:
        return 0.7
    
    def _assess_practical_applicability(self, text: str) -> float:
        return 0.6
    
    def _assess_knowledge_contribution(self, text: str) -> float:
        return 0.75
    
    def _calculate_overall_impact(self, text: str, nasa_analysis: Dict[str, Any], readability: Dict[str, Any]) -> float:
        return 0.72
    
    def extract_key_findings(self, text: str) -> List[str]:
        """Extract key research findings"""
        findings = []
        sentences = self.text_processor.sent_tokenize(text)
        
        result_indicators = ['found that', 'demonstrated', 'showed that', 'results indicate', 
                           'significantly', 'concluded that', 'evidence suggests']
        
        for sentence in sentences:
            if any(indicator in sentence.lower() for indicator in result_indicators):
                clean_finding = sentence.strip()
                if len(clean_finding) > 30 and len(clean_finding) < 300:
                    findings.append(clean_finding)
        
        return findings[:7]
    
    def analyze_methodology(self, text: str) -> Dict[str, Any]:
        """Analyze research methodology"""
        sections = self.text_processor.extract_document_sections(text)
        methods_text = sections.get('methods', '')
        
        return {
            'approach_type': self._classify_research_approach(methods_text),
            'experimental_design': self._assess_experimental_design(methods_text),
            'data_analysis': self._identify_analysis_methods(methods_text),
            'rigor_indicators': self._identify_rigor_indicators(methods_text)
        }
    
    def generate_recommendations(self, text: str, nasa_analysis: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # NASA mission alignment recommendations
        primary_mission = nasa_analysis.get('primary_mission')
        if primary_mission and primary_mission != 'unknown':
            mission_name = self.nasa_missions.get(primary_mission, {}).get('name', primary_mission)
            recommendations.append(f"Align research outcomes with {mission_name} objectives")
        
        # Research continuation recommendations
        recommendations.append("Consider follow-up studies to validate findings in space analog environments")
        recommendations.append("Explore technology transfer opportunities for mission applications")
        
        return recommendations
    
    def _classify_research_approach(self, methods_text: str) -> str:
        return "Experimental"
    
    def _assess_experimental_design(self, methods_text: str) -> str:
        return "Well-structured with appropriate controls"
    
    def _identify_analysis_methods(self, methods_text: str) -> List[str]:
        return ["Statistical analysis", "Data visualization"]
    
    def _identify_rigor_indicators(self, methods_text: str) -> List[str]:
        return ["Sample size justification", "Control groups", "Statistical validation"]
    
    def _generate_minimal_analysis(self, pdf_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate analysis for minimal content"""
        return {
            'document_overview': {
                'title': 'Minimal Content Document',
                'authors': [],
                'page_count': pdf_data.get('page_count', 0),
                'word_count': len(pdf_data.get('cleaned_text', '')),
                'processing_quality': {'status': 'minimal_content'}
            },
            'summary': self._generate_fallback_summary(pdf_data.get('cleaned_text', '')),
            'nasa_analysis': self.analyze_nasa_relevance(pdf_data.get('cleaned_text', ''), {}),
            'research_insights': {'key_discoveries': [], 'methodological_innovations': []},
            'impact_assessment': {'overall_impact_score': 0.3},
            'key_findings': [],
            'methodology_analysis': {},
            'recommendations': ['Document contains minimal analyzable content']
        }
    
    def _generate_error_analysis(self, pdf_data: Dict[str, Any], error_msg: str) -> Dict[str, Any]:
        """Generate analysis when processing fails"""
        return {
            'document_overview': {
                'title': 'Analysis Error',
                'authors': [],
                'page_count': pdf_data.get('page_count', 0),
                'word_count': len(pdf_data.get('cleaned_text', '')),
                'processing_quality': {'status': 'error', 'error': error_msg}
            },
            'summary': {'executive_summary': [f"Analysis failed: {error_msg}"]},
            'nasa_analysis': {'mission_relevance': {}, 'primary_mission': 'unknown'},
            'research_insights': {'key_discoveries': [], 'methodological_innovations': []},
            'impact_assessment': {'overall_impact_score': 0.0},
            'key_findings': [],
            'methodology_analysis': {},
            'recommendations': ['Please try again with a different document']
        }
    
    def _generate_fallback_summary(self, text: str) -> Dict[str, Any]:
        """Generate fallback summary when advanced methods fail"""
        fallback_sentences = self._fallback_summarize(text, self.summary_lines)
        
        return {
            'executive_summary': fallback_sentences,
            'technical_summary': {},
            'key_points': [],
            'research_highlights': [],
            'headline': 'Research Analysis',
            'takeaways': ['Basic analysis completed'],
            'summary_metrics': {'executive_length': len(fallback_sentences)}
        }
    
    def _fallback_summarize(self, text: str, lines: int) -> List[str]:
        """Ultimate fallback summarization method"""
        sentences = self.text_processor.sent_tokenize(text)
        
        if len(sentences) <= lines:
            return sentences[:lines]
        
        # Select diverse sentences from different parts of the document
        selected = []
        step = max(1, len(sentences) // lines)
        
        for i in range(0, len(sentences), step):
            if len(selected) < lines and i < len(sentences):
                selected.append(sentences[i])
        
        # Fill remaining slots if needed
        while len(selected) < lines and sentences:
            selected.append(sentences.pop())
        
        return selected[:lines]