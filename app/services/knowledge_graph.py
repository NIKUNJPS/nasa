import networkx as nx
from typing import List, Dict, Any, Set
import logging
from app.utils.text_processor import AdvancedTextProcessor

logger = logging.getLogger(__name__)

class NASAKnowledgeGraph:
    """Knowledge graph for NASA bioscience research relationships"""
    
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.text_processor = AdvancedTextProcessor()
        self._initialize_nasa_ontology()
    
    def _initialize_nasa_ontology(self):
        """Initialize NASA-specific ontology"""
        # Missions
        missions = ['artemis', 'iss', 'mars_exploration', 'deep_space', 'commercial_crew']
        for mission in missions:
            self.graph.add_node(mission, type='mission', category='nasa_program')
        
        # Research areas
        research_areas = [
            'space_biology', 'human_research', 'plant_science', 
            'microbial_studies', 'radiation_biology', 'astrobiology'
        ]
        for area in research_areas:
            self.graph.add_node(area, type='research_area', category='science')
        
        # Facilities
        facilities = ['iss', 'ames', 'johnson', 'kennedy', 'jet_propulsion_laboratory']
        for facility in facilities:
            self.graph.add_node(facility, type='facility', category='infrastructure')
    
    def build_document_graph(self, document_analysis: Dict[str, Any]) -> nx.MultiDiGraph:
        """Build knowledge graph from document analysis"""
        doc_graph = nx.MultiDiGraph()
        
        # Add document as central node
        doc_id = document_analysis.get('document_overview', {}).get('title', 'unknown')
        doc_graph.add_node(doc_id, type='document', **document_analysis.get('document_overview', {}))
        
        # Add missions
        nasa_analysis = document_analysis.get('nasa_analysis', {})
        for mission, score in nasa_analysis.get('mission_relevance', {}).items():
            if score > 0.3:
                doc_graph.add_node(mission, type='mission')
                doc_graph.add_edge(doc_id, mission, relationship='supports', strength=score)
        
        # Add research areas
        for area, score in nasa_analysis.get('research_areas', {}).items():
            if score > 0.3:
                doc_graph.add_node(area, type='research_area')
                doc_graph.add_edge(doc_id, area, relationship='contributes_to', strength=score)
        
        return doc_graph
    
    def find_related_documents(self, document_graph: nx.MultiDiGraph, all_documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Find documents related to the current one"""
        related = []
        current_missions = [node for node, data in document_graph.nodes(data=True) 
                          if data.get('type') == 'mission']
        current_areas = [node for node, data in document_graph.nodes(data=True) 
                       if data.get('type') == 'research_area']
        
        for doc in all_documents:
            doc_missions = doc.get('nasa_analysis', {}).get('mission_relevance', {})
            doc_areas = doc.get('nasa_analysis', {}).get('research_areas', {})
            
            # Calculate similarity score
            mission_overlap = len(set(current_missions) & set(doc_missions.keys()))
            area_overlap = len(set(current_areas) & set(doc_areas.keys()))
            
            similarity = (mission_overlap + area_overlap) / max(1, len(current_missions) + len(current_areas))
            
            if similarity > 0.2:
                related.append({
                    'document': doc.get('document_overview', {}).get('title', 'Unknown'),
                    'similarity_score': similarity,
                    'overlapping_missions': list(set(current_missions) & set(doc_missions.keys())),
                    'overlapping_areas': list(set(current_areas) & set(doc_areas.keys()))
                })
        
        return sorted(related, key=lambda x: x['similarity_score'], reverse=True)[:5]