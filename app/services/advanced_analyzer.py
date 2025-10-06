import numpy as np
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import networkx as nx
from app.utils.text_processor import AdvancedTextProcessor
import logging

logger = logging.getLogger(__name__)

class AdvancedDocumentAnalyzer:
    """Advanced document analysis with NASA-specific intelligence"""
    
    def __init__(self):
        self.text_processor = AdvancedTextProcessor()
        try:
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self.embedding_model = None
    
    def analyze_document_architecture(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive document architecture analysis"""
        try:
            sentences = self.text_processor.sent_tokenize(text)
            
            if not sentences or len(sentences) < 3:
                return self._generate_minimal_analysis(text)
            
            # Generate embeddings
            sentence_embeddings = self.embedding_model.encode(sentences) if self.embedding_model else None
            
            # Perform multiple analyses
            structural_analysis = self._analyze_document_structure(sentences, sentence_embeddings)
            topical_analysis = self._analyze_topical_structure(sentences, sentence_embeddings)
            coherence_analysis = self._analyze_document_coherence(sentences, sentence_embeddings)
            nasa_context = self._analyze_nasa_context(text, metadata)
            
            return {
                'structural_analysis': structural_analysis,
                'topical_analysis': topical_analysis,
                'coherence_analysis': coherence_analysis,
                'nasa_context_analysis': nasa_context,
                'quality_metrics': self._calculate_quality_metrics(text, sentences)
            }
            
        except Exception as e:
            logger.error(f"Document architecture analysis failed: {e}")
            return self._generate_fallback_analysis(text)
    
    def _analyze_document_structure(self, sentences: List[str], embeddings: np.ndarray) -> Dict[str, Any]:
        """Analyze document structure and organization"""
        if embeddings is None or len(sentences) < 5:
            return {'status': 'insufficient_data', 'message': 'Not enough content for structural analysis'}
        
        # Calculate sentence similarities
        similarity_matrix = cosine_similarity(embeddings)
        
        # Build document graph
        doc_graph = self._build_document_graph(sentences, similarity_matrix)
        
        # Analyze connectivity
        connectivity_metrics = self._calculate_connectivity_metrics(doc_graph)
        
        # Identify key sentences
        key_sentences = self._extract_central_sentences(doc_graph, sentences)
        
        # Detect transitions
        transitions = self._detect_document_transitions(sentences, similarity_matrix)
        
        return {
            'sentence_count': len(sentences),
            'connectivity_metrics': connectivity_metrics,
            'key_sentences': key_sentences,
            'transitions': transitions,
            'coherence_score': np.mean(similarity_matrix) if similarity_matrix.size > 0 else 0.0
        }
    
    def _build_document_graph(self, sentences: List[str], similarity_matrix: np.ndarray) -> nx.Graph:
        """Build graph representing document structure"""
        graph = nx.Graph()
        
        for i, sentence in enumerate(sentences):
            graph.add_node(i, 
                         sentence=sentence, 
                         length=len(sentence),
                         position=i)
        
        # Add edges based on similarity
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                if similarity_matrix[i][j] > 0.4:  # Threshold for meaningful connection
                    graph.add_edge(i, j, weight=similarity_matrix[i][j])
        
        return graph
    
    def _calculate_connectivity_metrics(self, graph: nx.Graph) -> Dict[str, float]:
        """Calculate graph connectivity metrics"""
        if len(graph.nodes) == 0:
            return {}
        
        try:
            return {
                'average_degree': np.mean([d for n, d in graph.degree()]),
                'density': nx.density(graph),
                'connected_components': nx.number_connected_components(graph),
                'average_clustering': nx.average_clustering(graph),
                'assortativity': nx.degree_assortativity_coefficient(graph) if len(graph.nodes) > 1 else 0.0
            }
        except Exception as e:
            logger.warning(f"Graph metrics calculation failed: {e}")
            return {}
    
    def _extract_central_sentences(self, graph: nx.Graph, sentences: List[str]) -> List[Dict[str, Any]]:
        """Extract central sentences using multiple centrality measures"""
        if len(graph.nodes) == 0:
            return []
        
        try:
            centralities = {}
            
            # Degree centrality
            degree_centrality = nx.degree_centrality(graph)
            centralities['degree'] = degree_centrality
            
            # Betweenness centrality
            if len(graph.nodes) > 2:
                betweenness_centrality = nx.betweenness_centrality(graph)
                centralities['betweenness'] = betweenness_centrality
            
            # Eigenvector centrality
            try:
                eigenvector_centrality = nx.eigenvector_centrality(graph, max_iter=1000)
                centralities['eigenvector'] = eigenvector_centrality
            except:
                pass
            
            # Combine scores
            combined_scores = {}
            for node in graph.nodes:
                scores = [centralities[measure].get(node, 0) for measure in centralities]
                combined_scores[node] = np.mean(scores)
            
            # Get top sentences
            top_nodes = sorted(combined_scores, key=combined_scores.get, reverse=True)[:5]
            
            return [
                {
                    'sentence': sentences[node],
                    'position': node,
                    'combined_centrality': combined_scores[node],
                    'sentence_length': len(sentences[node])
                }
                for node in top_nodes
            ]
            
        except Exception as e:
            logger.warning(f"Central sentence extraction failed: {e}")
            return []
    
    def _detect_document_transitions(self, sentences: List[str], similarity_matrix: np.ndarray) -> List[Dict[str, Any]]:
        """Detect major transitions in the document"""
        transitions = []
        
        if len(sentences) < 10:
            return transitions
        
        # Calculate local similarity changes
        window_size = 3
        for i in range(window_size, len(sentences) - window_size):
            prev_similarity = np.mean(similarity_matrix[i-window_size:i, i-window_size:i])
            next_similarity = np.mean(similarity_matrix[i:i+window_size, i:i+window_size])
            
            similarity_change = abs(next_similarity - prev_similarity)
            
            if similarity_change > 0.3:  # Significant transition threshold
                transitions.append({
                    'position': i,
                    'sentence': sentences[i],
                    'similarity_change': similarity_change,
                    'type': 'major' if similarity_change > 0.5 else 'moderate'
                })
        
        return transitions[:10]  # Limit to top 10 transitions
    
    def _analyze_topical_structure(self, sentences: List[str], embeddings: np.ndarray) -> Dict[str, Any]:
        """Analyze topical structure and themes"""
        if embeddings is None or len(sentences) < 5:
            return {'status': 'insufficient_data'}
        
        try:
            # Determine optimal number of clusters
            n_clusters = min(8, max(2, len(sentences) // 10))
            
            # Perform clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(embeddings)
            
            # Analyze clusters
            topics = []
            for cluster_id in range(n_clusters):
                cluster_sentences = [sentences[i] for i, c in enumerate(clusters) if c == cluster_id]
                if cluster_sentences:
                    topic_analysis = self._analyze_topic_cluster(cluster_sentences, cluster_id)
                    topics.append(topic_analysis)
            
            # Calculate inter-topic distances
            topic_diversity = self._calculate_topic_diversity(kmeans.cluster_centers_)
            
            return {
                'topic_count': n_clusters,
                'topics': topics,
                'topic_diversity': topic_diversity,
                'cluster_quality': f"{len([t for t in topics if t['sentence_count'] > 2])}/{n_clusters} substantial topics"
            }
            
        except Exception as e:
            logger.warning(f"Topical analysis failed: {e}")
            return {'status': 'analysis_failed', 'error': str(e)}
    
    def _analyze_topic_cluster(self, sentences: List[str], cluster_id: int) -> Dict[str, Any]:
        """Analyze individual topic cluster"""
        combined_text = ' '.join(sentences)
        key_phrases = self.text_processor.extract_key_phrases(combined_text, top_k=5)
        
        # Find representative sentence (most central in semantic space)
        representative = max(sentences, key=len) if sentences else ""
        
        return {
            'topic_id': cluster_id,
            'representative_sentence': representative[:150] + "..." if len(representative) > 150 else representative,
            'sentence_count': len(sentences),
            'key_phrases': [phrase[0] for phrase in key_phrases],
            'average_sentence_length': np.mean([len(s) for s in sentences]) if sentences else 0
        }
    
    def _calculate_topic_diversity(self, centers: np.ndarray) -> float:
        """Calculate diversity between topics"""
        if len(centers) < 2:
            return 0.0
        
        distances = []
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                distance = np.linalg.norm(centers[i] - centers[j])
                distances.append(distance)
        
        return np.mean(distances) if distances else 0.0
    
    def _analyze_document_coherence(self, sentences: List[str], embeddings: np.ndarray) -> Dict[str, Any]:
        """Analyze document coherence and flow"""
        if embeddings is None or len(sentences) < 3:
            return {'status': 'insufficient_data'}
        
        similarity_matrix = cosine_similarity(embeddings)
        
        # Local coherence (adjacent sentences)
        local_coherences = []
        for i in range(len(sentences) - 1):
            local_coherences.append(similarity_matrix[i][i + 1])
        
        # Global coherence (overall structure)
        global_coherence = np.mean(similarity_matrix)
        
        # Coherence patterns
        coherence_pattern = 'consistent' if np.std(local_coherences) < 0.2 else 'variable'
        
        return {
            'global_coherence': global_coherence,
            'average_local_coherence': np.mean(local_coherences) if local_coherences else 0.0,
            'coherence_consistency': np.std(local_coherences) if local_coherences else 0.0,
            'coherence_pattern': coherence_pattern,
            'weak_links': len([c for c in local_coherences if c < 0.3])
        }
    
    def _analyze_nasa_context(self, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze NASA-specific context and relevance"""
        text_lower = text.lower()
        
        # Mission relevance scoring
        mission_scores = {}
        mission_keywords = {
            'artemis': ['artemis', 'lunar', 'moon', 'gateway', 'sustainable presence'],
            'iss': ['international space station', 'iss', 'microgravity', 'orbital research'],
            'mars': ['mars', 'martian', 'red planet', 'perseverance', 'ingenuity'],
            'deep_space': ['deep space', 'interplanetary', 'long duration', 'radiation protection']
        }
        
        for mission, keywords in mission_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            mission_scores[mission] = score / len(keywords)  # Normalize
        
        # Research impact indicators
        impact_indicators = {
            'mission_critical': any(term in text_lower for term in 
                                  ['life support', 'radiation protection', 'food production']),
            'technology_development': any(term in text_lower for term in 
                                        ['technology', 'system', 'prototype', 'engineering']),
            'human_health': any(term in text_lower for term in 
                              ['health', 'medical', 'physiological', 'psychological']),
            'fundamental_science': any(term in text_lower for term in 
                                     ['mechanism', 'principle', 'fundamental', 'basic research'])
        }
        
        return {
            'mission_relevance': mission_scores,
            'primary_mission': max(mission_scores, key=mission_scores.get) if mission_scores else 'unknown',
            'impact_indicators': impact_indicators,
            'nasa_terminology_density': sum(1 for keyword in 
                                          [kw for kws in mission_keywords.values() for kw in kws] 
                                          if keyword in text_lower) / len(text_lower.split()) * 1000,
            'recommended_audience': self._determine_target_audience(text_lower, impact_indicators)
        }
    
    def _determine_target_audience(self, text_lower: str, impact_indicators: Dict[str, bool]) -> List[str]:
        """Determine target audience for the research"""
        audiences = []
        
        if impact_indicators['mission_critical']:
            audiences.append('mission_planners')
        if impact_indicators['technology_development']:
            audiences.append('engineers')
        if impact_indicators['human_health']:
            audiences.append('medical_teams')
        if impact_indicators['fundamental_science']:
            audiences.append('researchers')
        if not audiences:
            audiences.append('general_scientific_community')
        
        return audiences
    
    def _calculate_quality_metrics(self, text: str, sentences: List[str]) -> Dict[str, Any]:
        """Calculate comprehensive quality metrics"""
        readability = self.text_processor.calculate_readability_metrics(text)
        
        return {
            'readability': readability,
            'content_density': len(text) / max(1, len(sentences)),
            'structural_complexity': len(sentences) / max(1, readability.get('sentence_count', 1)),
            'information_richness': readability.get('lexical_diversity', 0) * len(text) / 1000,
            'overall_quality_score': min(1.0, (readability.get('lexical_diversity', 0) + 
                                             (len(text) / 5000) + 
                                             (len(sentences) / 50)) / 3)
        }
    
    def _generate_minimal_analysis(self, text: str) -> Dict[str, Any]:
        """Generate analysis for minimal content"""
        return {
            'structural_analysis': {'status': 'minimal_content', 'sentence_count': len(self.text_processor.sent_tokenize(text))},
            'topical_analysis': {'status': 'minimal_content'},
            'coherence_analysis': {'status': 'minimal_content'},
            'nasa_context_analysis': self._analyze_nasa_context(text, {}),
            'quality_metrics': self._calculate_quality_metrics(text, self.text_processor.sent_tokenize(text))
        }
    
    def _generate_fallback_analysis(self, text: str) -> Dict[str, Any]:
        """Generate fallback analysis when main analysis fails"""
        sentences = self.text_processor.sent_tokenize(text)
        return {
            'structural_analysis': {'status': 'fallback', 'sentence_count': len(sentences)},
            'topical_analysis': {'status': 'fallback'},
            'coherence_analysis': {'status': 'fallback'},
            'nasa_context_analysis': self._analyze_nasa_context(text, {}),
            'quality_metrics': self._calculate_quality_metrics(text, sentences)
        }