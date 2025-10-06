from typing import List, Dict, Any
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class VisualizationGenerator:
    """Generate interactive visualizations for NASA research data"""
    
    def __init__(self):
        self.color_scheme = {
            'nasa_blue': '#0B3D91',
            'nasa_red': '#FC3D21',
            'mission_artemis': '#1E88E5',
            'mission_iss': '#43A047',
            'mission_mars': '#E53935',
            'mission_deep_space': '#8E24AA'
        }
    
    def generate_mission_relevance_chart(self, nasa_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate mission relevance radar chart"""
        mission_scores = nasa_analysis.get('mission_relevance', {})
        
        if not mission_scores:
            return {'error': 'No mission relevance data available'}
        
        missions = list(mission_scores.keys())
        scores = list(mission_scores.values())
        
        fig = go.Figure(data=go.Scatterpolar(
            r=scores + [scores[0]],  # Close the radar
            theta=missions + [missions[0]],
            fill='toself',
            line=dict(color=self.color_scheme['nasa_blue']),
            name='Mission Relevance'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=False,
            title='NASA Mission Relevance Assessment'
        )
        
        return {'plotly_json': fig.to_json(), 'type': 'radar'}
    
    def generate_impact_assessment_chart(self, impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Generate impact assessment bar chart"""
        metrics = {
            'Scientific Rigor': impact_assessment.get('scientific_rigor', 0),
            'Innovation': impact_assessment.get('innovation_score', 0),
            'NASA Relevance': impact_assessment.get('nasa_relevance', {}).get('overall', 0),
            'Practical Application': impact_assessment.get('practical_applicability', 0),
            'Knowledge Contribution': impact_assessment.get('knowledge_contribution', 0)
        }
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(metrics.keys()),
                y=list(metrics.values()),
                marker_color=[self.color_scheme['nasa_blue'], 
                            self.color_scheme['nasa_red'],
                            self.color_scheme['mission_artemis'],
                            self.color_scheme['mission_iss'],
                            self.color_scheme['mission_mars']]
            )
        ])
        
        fig.update_layout(
            title='Research Impact Assessment',
            yaxis=dict(range=[0, 1]),
            xaxis_tickangle=-45
        )
        
        return {'plotly_json': fig.to_json(), 'type': 'bar'}
    
    def generate_research_timeline(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate research timeline visualization"""
        timeline_data = []
        
        for doc in documents:
            overview = doc.get('document_overview', {})
            nasa_analysis = doc.get('nasa_analysis', {})
            
            timeline_data.append({
                'title': overview.get('title', 'Unknown'),
                'year': overview.get('publication_year', 2023),
                'mission': nasa_analysis.get('primary_mission', 'unknown'),
                'impact_score': doc.get('impact_assessment', {}).get('overall_impact_score', 0.5)
            })
        
        if not timeline_data:
            return {'error': 'No timeline data available'}
        
        df = pd.DataFrame(timeline_data)
        
        fig = px.scatter(df, x='year', y='impact_score', color='mission',
                        size='impact_score', hover_data=['title'],
                        color_discrete_map={
                            'artemis': self.color_scheme['mission_artemis'],
                            'iss': self.color_scheme['mission_iss'],
                            'mars': self.color_scheme['mission_mars'],
                            'deep_space': self.color_scheme['mission_deep_space']
                        })
        
        fig.update_layout(
            title='NASA Bioscience Research Timeline',
            xaxis_title='Publication Year',
            yaxis_title='Impact Score'
        )
        
        return {'plotly_json': fig.to_json(), 'type': 'scatter'}