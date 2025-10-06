from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class MissionImpactPredictor:
    """Predict mission impact and relevance for NASA bioscience research"""
    
    def __init__(self):
        self.nasa_missions = {
            "artemis": {
                "name": "Artemis Program",
                "focus": "Lunar Exploration and Sustainable Presence",
                "keywords": ["lunar", "moon", "artemis", "gateway", "surface", "sustainable"]
            },
            "iss": {
                "name": "International Space Station",
                "focus": "Microgravity Research and Technology Development", 
                "keywords": ["iss", "microgravity", "space station", "orbital", "station"]
            },
            "mars": {
                "name": "Mars Exploration",
                "focus": "Red Planet Exploration and Human Mission Preparation",
                "keywords": ["mars", "martian", "red planet", "perseverance", "ingenuity"]
            },
            "deep_space": {
                "name": "Deep Space Exploration",
                "focus": "Interplanetary Missions and Radiation Protection",
                "keywords": ["deep space", "interplanetary", "long duration", "radiation protection"]
            }
        }
    
    def predict_mission_impact(self, document_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Predict impact on NASA missions"""
        try:
            nasa_analysis = document_analysis.get('nasa_analysis', {})
            impact_assessment = document_analysis.get('impact_assessment', {})
            
            mission_scores = nasa_analysis.get('mission_relevance', {})
            impact_score = impact_assessment.get('overall_impact_score', 0)
            
            # Calculate mission-specific impact
            mission_impact = {}
            for mission, relevance in mission_scores.items():
                if relevance > 0.1:  # Lower threshold to catch more missions
                    mission_impact[mission] = {
                        'relevance_score': relevance,
                        'impact_score': relevance * impact_score,
                        'priority_level': self._determine_priority_level(relevance, impact_score),
                        'recommended_actions': self._suggest_mission_actions(mission, relevance),
                        'mission_name': self.nasa_missions.get(mission, {}).get('name', mission)
                    }
            
            # Find highest impact mission
            highest_impact = None
            if mission_impact:
                highest_impact = max(mission_impact.keys(), 
                                   key=lambda x: mission_impact[x]['impact_score'])
            
            return {
                'mission_impact_predictions': mission_impact,
                'highest_impact_mission': highest_impact,
                'overall_mission_readiness': self._assess_mission_readiness(mission_impact),
                'timeline_estimates': self._estimate_implementation_timeline(mission_impact),
                'strategic_recommendations': self._generate_strategic_recommendations(mission_impact)
            }
            
        except Exception as e:
            logger.error(f"Mission impact prediction failed: {e}")
            return self._generate_fallback_prediction()
    
    def _determine_priority_level(self, relevance: float, impact: float) -> str:
        """Determine priority level for mission integration"""
        score = relevance * impact
        
        if score > 0.6:
            return 'high'
        elif score > 0.3:
            return 'medium'
        elif score > 0.1:
            return 'low'
        else:
            return 'minimal'
    
    def _suggest_mission_actions(self, mission: str, relevance: float) -> List[str]:
        """Suggest actions for mission integration"""
        actions = []
        mission_info = self.nasa_missions.get(mission, {})
        mission_name = mission_info.get('name', mission)
        
        if relevance > 0.7:
            actions.append(f"Immediate integration into {mission_name} planning")
            actions.append("Consider for technology demonstration")
            actions.append("Prioritize for funding and resources")
        elif relevance > 0.5:
            actions.append(f"Evaluate for next {mission_name} cycle")
            actions.append("Include in research portfolio review")
            actions.append("Schedule technical assessment")
        elif relevance > 0.3:
            actions.append(f"Monitor for {mission_name} relevance")
            actions.append("Consider for foundational research")
            actions.append("Track for future applicability")
        else:
            actions.append("Maintain as reference material")
            actions.append("Review during annual assessment")
        
        return actions
    
    def _assess_mission_readiness(self, mission_impact: Dict[str, Any]) -> str:
        """Assess overall readiness for mission integration"""
        if not mission_impact:
            return 'low'
        
        high_impact_count = sum(1 for mission in mission_impact.values() 
                              if mission['priority_level'] == 'high')
        medium_impact_count = sum(1 for mission in mission_impact.values() 
                                if mission['priority_level'] == 'medium')
        
        if high_impact_count >= 2:
            return 'high'
        elif high_impact_count >= 1 or medium_impact_count >= 2:
            return 'medium'
        else:
            return 'low'
    
    def _estimate_implementation_timeline(self, mission_impact: Dict[str, Any]) -> Dict[str, str]:
        """Estimate implementation timeline"""
        high_priority_missions = [m for m, data in mission_impact.items() 
                                if data['priority_level'] == 'high']
        medium_priority_missions = [m for m, data in mission_impact.items() 
                                  if data['priority_level'] == 'medium']
        
        if high_priority_missions:
            return {
                'short_term': '6-12 months',
                'medium_term': '1-2 years', 
                'long_term': '2-3 years',
                'description': 'Rapid integration possible for high-priority missions'
            }
        elif medium_priority_missions:
            return {
                'short_term': '1-2 years',
                'medium_term': '2-3 years',
                'long_term': '3-5 years',
                'description': 'Moderate timeline for medium-priority integration'
            }
        else:
            return {
                'short_term': '2-3 years',
                'medium_term': '3-5 years',
                'long_term': '5+ years',
                'description': 'Long-term consideration for foundational research'
            }
    
    def _generate_strategic_recommendations(self, mission_impact: Dict[str, Any]) -> List[str]:
        """Generate strategic recommendations based on mission impact"""
        recommendations = []
        
        high_impact_missions = [m for m, data in mission_impact.items() 
                              if data['priority_level'] == 'high']
        medium_impact_missions = [m for m, data in mission_impact.items() 
                                if data['priority_level'] == 'medium']
        
        if high_impact_missions:
            mission_names = [self.nasa_missions.get(m, {}).get('name', m) 
                           for m in high_impact_missions]
            recommendations.append(f"Focus resources on {', '.join(mission_names)} integration")
            recommendations.append("Expedite technology transfer processes")
            recommendations.append("Coordinate with mission planning teams")
        
        if medium_impact_missions:
            mission_names = [self.nasa_missions.get(m, {}).get('name', m) 
                           for m in medium_impact_missions]
            recommendations.append(f"Plan for future integration with {', '.join(mission_names)}")
            recommendations.append("Conduct detailed feasibility studies")
        
        if not high_impact_missions and not medium_impact_missions:
            recommendations.append("Maintain as reference for future mission planning")
            recommendations.append("Consider for basic research and technology development")
        
        # Add general recommendations
        recommendations.append("Establish cross-program collaboration channels")
        recommendations.append("Monitor research progress for emerging applications")
        
        return recommendations
    
    def _generate_fallback_prediction(self) -> Dict[str, Any]:
        """Generate fallback prediction when analysis fails"""
        return {
            'mission_impact_predictions': {},
            'highest_impact_mission': None,
            'overall_mission_readiness': 'unknown',
            'timeline_estimates': {
                'short_term': 'unknown',
                'medium_term': 'unknown', 
                'long_term': 'unknown',
                'description': 'Analysis unavailable'
            },
            'strategic_recommendations': [
                "Conduct manual assessment of research relevance",
                "Review with subject matter experts",
                "Consider for general NASA research portfolio"
            ]
        }
    
    def analyze_cross_mission_synergies(self, mission_impact: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze potential synergies between multiple missions"""
        synergies = {}
        missions = list(mission_impact.keys())
        
        for i, mission1 in enumerate(missions):
            for mission2 in missions[i+1:]:
                if (mission_impact[mission1]['priority_level'] in ['high', 'medium'] and
                    mission_impact[mission2]['priority_level'] in ['high', 'medium']):
                    
                    synergy_key = f"{mission1}_{mission2}"
                    synergies[synergy_key] = {
                        'missions': [mission1, mission2],
                        'combined_impact': (mission_impact[mission1]['impact_score'] + 
                                          mission_impact[mission2]['impact_score']) / 2,
                        'synergy_opportunities': self._identify_synergy_opportunities(mission1, mission2)
                    }
        
        return synergies
    
    def _identify_synergy_opportunities(self, mission1: str, mission2: str) -> List[str]:
        """Identify specific synergy opportunities between missions"""
        opportunities = []
        
        mission1_info = self.nasa_missions.get(mission1, {})
        mission2_info = self.nasa_missions.get(mission2, {})
        
        mission1_name = mission1_info.get('name', mission1)
        mission2_name = mission2_info.get('name', mission2)
        
        opportunities.append(f"Shared technology development between {mission1_name} and {mission2_name}")
        opportunities.append(f"Cross-training of personnel for {mission1_name} and {mission2_name} operations")
        opportunities.append(f"Integrated research protocols for {mission1_name} and {mission2_name}")
        
        return opportunities