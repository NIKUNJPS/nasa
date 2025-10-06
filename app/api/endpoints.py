from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks, Depends
from fastapi.responses import JSONResponse
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime
import logging
import traceback

from app.services.pdf_processor import AdvancedPDFProcessor
from app.services.ai_analyzer import AdvancedAIAnalyzer
from app.services.knowledge_graph import NASAKnowledgeGraph
from app.services.mission_predictor import MissionImpactPredictor
from app.services.visualization_generator import VisualizationGenerator
from app.api.dependencies import get_ai_analyzer, get_pdf_processor, verify_api_key
from config.settings import settings

logger = logging.getLogger(__name__)

router = APIRouter()

# In-memory session storage (replace with database in production)
sessions = {}

class SessionManager:
    """Advanced session management"""
    
    @staticmethod
    def create_session():
        session_id = str(uuid.uuid4())
        sessions[session_id] = {
            'id': session_id,
            'created_at': datetime.now().isoformat(),
            'updated_at': datetime.now().isoformat(),
            'status': 'active',
            'documents': [],
            'analyses': {},
            'summaries': {},
            'visualizations': {},
            'metadata': {
                'document_count': 0,
                'total_pages': 0,
                'total_words': 0
            }
        }
        return session_id
    
    @staticmethod
    def get_session(session_id: str):
        session = sessions.get(session_id)
        if session:
            session['updated_at'] = datetime.now().isoformat()
        return session
    
    @staticmethod
    def update_session(session_id: str, updates: Dict[str, Any]):
        if session_id in sessions:
            sessions[session_id].update(updates)
            sessions[session_id]['updated_at'] = datetime.now().isoformat()
            return True
        return False
    
    @staticmethod
    def delete_session(session_id: str):
        if session_id in sessions:
            del sessions[session_id]
            return True
        return False
    
    @staticmethod
    def add_document_to_session(session_id: str, document_data: Dict[str, Any]):
        """Add document to session with metadata updates"""
        if session_id not in sessions:
            return False
        
        session = sessions[session_id]
        session['documents'].append(document_data)
        
        # Update session metadata
        session['metadata']['document_count'] = len(session['documents'])
        session['metadata']['total_pages'] += document_data.get('page_count', 0)
        session['metadata']['total_words'] += document_data.get('word_count', 0)
        
        return True

@router.post("/upload")
async def upload_pdfs(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = Form(None),
    pdf_processor: AdvancedPDFProcessor = Depends(get_pdf_processor),
    ai_analyzer: AdvancedAIAnalyzer = Depends(get_ai_analyzer)
):
    """Upload and process PDF documents with comprehensive analysis"""
    try:
        if not files:
            raise HTTPException(400, "No files provided")
        
        # Validate file count
        if len(files) > 10:
            raise HTTPException(400, "Maximum 10 files allowed per upload")
        
        # Debug: Check what session_id we're getting
        logger.info(f"Received session_id: {session_id}")
        
        # FIX: Check if session_id is the literal string 'string' and create new session
        if not session_id or session_id == 'string':
            session_id = SessionManager.create_session()
            logger.info(f"Created new session: {session_id}")
        else:
            # Validate existing session
            if not SessionManager.get_session(session_id):
                session_id = SessionManager.create_session()
                logger.info(f"Invalid session provided, created new: {session_id}")
        
        processed_docs = []
        failed_docs = []
        
        for file in files:
            try:
                logger.info(f"Processing file: {file.filename}")
                
                # Process PDF
                pdf_data = await pdf_processor.process_uploaded_file(file)
                
                # Generate document ID
                doc_id = f"doc_{uuid.uuid4().hex[:8]}"
                
                # Perform AI analysis
                analysis_result = ai_analyzer.analyze_pdf_document(pdf_data)
                
                # Prepare document data
                document_data = {
                    'id': doc_id,
                    'filename': file.filename,
                    'uploaded_at': datetime.now().isoformat(),
                    'file_size': len(await file.read()),
                    'page_count': pdf_data['page_count'],
                    'word_count': len(pdf_data['cleaned_text'].split()),
                    'metadata': pdf_data['metadata'],
                    'content_preview': pdf_data['cleaned_text'][:500] + "..." if len(pdf_data['cleaned_text']) > 500 else pdf_data['cleaned_text'],
                    'processing_status': 'completed'
                }
                
                # Update session - FIX: Ensure session exists
                if not SessionManager.get_session(session_id):
                    session_id = SessionManager.create_session()
                    logger.info(f"Session was missing, recreated: {session_id}")
                
                SessionManager.add_document_to_session(session_id, document_data)
                sessions[session_id]['analyses'][doc_id] = analysis_result
                
                processed_docs.append({
                    'document_id': doc_id,
                    'filename': file.filename,
                    'status': 'processed',
                    'analysis_available': True,
                    'page_count': pdf_data['page_count'],
                    'word_count': document_data['word_count']
                })
                
                logger.info(f"Successfully processed: {file.filename}")
                
            except Exception as e:
                logger.error(f"Failed to process {file.filename}: {str(e)}")
                logger.error(traceback.format_exc())
                failed_docs.append({
                    'filename': file.filename,
                    'error': str(e),
                    'status': 'failed'
                })
        
        return {
            'session_id': session_id,
            'processed_documents': processed_docs,
            'failed_documents': failed_docs,
            'total_processed': len(processed_docs),
            'total_failed': len(failed_docs),
            'message': f'Processed {len(processed_docs)} documents successfully'
        }
        
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(500, f"Upload failed: {str(e)}")

@router.get("/session/{session_id}")
async def get_session_status(session_id: str):
    """Get comprehensive session status and documents"""
    session = SessionManager.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    
    return {
        'session_id': session_id,
        'status': session['status'],
        'created_at': session['created_at'],
        'updated_at': session['updated_at'],
        'metadata': session['metadata'],
        'document_count': len(session['documents']),
        'documents': session['documents']
    }

@router.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear session and all associated data"""
    if SessionManager.delete_session(session_id):
        return {"message": "Session cleared successfully"}
    else:
        raise HTTPException(404, "Session not found")

@router.post("/analyze/mission-impact")
async def analyze_mission_impact(
    session_id: str = Form(...),
    document_id: str = Form(...),
    ai_analyzer: AdvancedAIAnalyzer = Depends(get_ai_analyzer)
):
    """Analyze mission impact for specific document"""
    session = SessionManager.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    
    if document_id not in session['analyses']:
        raise HTTPException(404, "Document analysis not found")
    
    analysis = session['analyses'][document_id]
    
    # Use mission predictor for advanced analysis
    mission_predictor = MissionImpactPredictor()
    mission_impact = mission_predictor.predict_mission_impact(analysis)
    
    return {
        'document_id': document_id,
        'session_id': session_id,
        'mission_impact': mission_impact,
        'nasa_analysis': analysis.get('nasa_analysis', {}),
        'impact_assessment': analysis.get('impact_assessment', {}),
        'key_findings': analysis.get('key_findings', [])
    }

@router.post("/search")
async def search_documents(
    query: str = Form(...),
    session_id: Optional[str] = Form(None),
    search_type: str = Form("content")
):
    """Advanced document search with multiple search types"""
    results = []
    
    if session_id:
        # Search within session
        session = SessionManager.get_session(session_id)
        if session:
            for doc in session['documents']:
                matches = False
                match_details = {}
                
                if search_type == "content" and query.lower() in doc.get('content_preview', '').lower():
                    matches = True
                    match_details['type'] = 'content'
                    match_details['snippet'] = _extract_search_snippet(doc.get('content_preview', ''), query)
                
                elif search_type == "metadata" and query.lower() in doc.get('filename', '').lower():
                    matches = True
                    match_details['type'] = 'filename'
                
                elif search_type == "author" and any(query.lower() in author.lower() 
                                                   for author in doc.get('metadata', {}).get('content_analysis', {}).get('authors', [])):
                    matches = True
                    match_details['type'] = 'author'
                
                if matches:
                    results.append({
                        'document_id': doc['id'],
                        'filename': doc['filename'],
                        'match_details': match_details,
                        'relevance_score': 0.8  # Simplified scoring
                    })
    else:
        # Global search across all sessions
        for sess_id, session in sessions.items():
            for doc in session['documents']:
                if query.lower() in doc.get('filename', '').lower():
                    results.append({
                        'document_id': doc['id'],
                        'session_id': sess_id,
                        'filename': doc['filename'],
                        'match_type': 'filename'
                    })
    
    return {
        'query': query,
        'search_type': search_type,
        'results': results,
        'total_matches': len(results)
    }

@router.get("/results/{session_id}")
async def get_complete_results(session_id: str):
    """Get complete analysis results for session"""
    session = SessionManager.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    
    # Generate session-level insights
    session_insights = generate_session_insights(session['analyses'])
    
    return {
        'session_id': session_id,
        'analyses': session['analyses'],
        'session_insights': session_insights,
        'document_count': len(session['documents']),
        'summary': {
            'total_documents': len(session['documents']),
            'analyses_completed': len(session['analyses']),
            'average_relevance_score': calculate_average_relevance(session['analyses']),
            'primary_research_areas': identify_primary_research_areas(session['analyses'])
        }
    }

@router.get("/visualizations/{session_id}")
async def get_visualizations(session_id: str):
    """Get visualization data for session"""
    session = SessionManager.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    
    # Generate visualization data
    viz_generator = VisualizationGenerator()
    visualizations = {}
    
    # Mission relevance chart for first document
    if session['analyses']:
        first_doc_id = next(iter(session['analyses']))
        first_analysis = session['analyses'][first_doc_id]
        
        mission_chart = viz_generator.generate_mission_relevance_chart(
            first_analysis.get('nasa_analysis', {})
        )
        visualizations['mission_relevance'] = mission_chart
        
        impact_chart = viz_generator.generate_impact_assessment_chart(
            first_analysis.get('impact_assessment', {})
        )
        visualizations['impact_assessment'] = impact_chart
    
    # Research timeline if multiple documents
    if len(session['documents']) > 1:
        timeline_viz = viz_generator.generate_research_timeline(
            list(session['analyses'].values())
        )
        visualizations['research_timeline'] = timeline_viz
    
    # Update session with visualizations
    sessions[session_id]['visualizations'] = visualizations
    
    return {
        'session_id': session_id,
        'visualizations': visualizations,
        'chart_types': list(visualizations.keys())
    }

@router.post("/summarize")
async def summarize_article(
    session_id: Optional[str] = Form(None),
    document_id: Optional[str] = Form(None),
    text: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    summary_type: str = Form("executive"),
    ai_analyzer: AdvancedAIAnalyzer = Depends(get_ai_analyzer),
    pdf_processor: AdvancedPDFProcessor = Depends(get_pdf_processor)
):
    """Advanced article summarization with multiple options"""
    try:
        content = ""
        doc_id = document_id or f"doc_{uuid.uuid4().hex[:8]}"
        analysis_result = None
        
        # Determine input source
        if file and file.filename:
            if not file.filename.lower().endswith('.pdf'):
                raise HTTPException(400, "Only PDF files are supported")
            
            pdf_data = await pdf_processor.process_uploaded_file(file)
            content = pdf_data['cleaned_text']
            analysis_result = ai_analyzer.analyze_pdf_document(pdf_data)
            
        elif text:
            content = text
            # Create minimal analysis for text input
            pdf_data_temp = {'cleaned_text': content, 'metadata': {}}
            analysis_result = ai_analyzer.analyze_pdf_document(pdf_data_temp)
            
        elif session_id and document_id:
            session = SessionManager.get_session(session_id)
            if session and document_id in session['analyses']:
                analysis_result = session['analyses'][document_id]
                # Extract text from analysis
                executive_summary = analysis_result.get('summary', {}).get('executive_summary', [])
                content = " ".join(executive_summary)
            else:
                raise HTTPException(404, "Document not found in session")
        else:
            raise HTTPException(
                400, 
                "Provide either: file, text, or session_id+document_id"
            )
        
        if not content and not analysis_result:
            raise HTTPException(400, "No content available for summarization")
        
        # Generate summary based on type
        if summary_type == "executive" and analysis_result:
            summary_data = analysis_result['summary']
        elif summary_type == "technical" and analysis_result:
            summary_data = analysis_result['summary'].get('technical_summary', {})
        else:
            # Fallback to basic summarization
            basic_summary = ai_analyzer._generate_executive_summary(content, {})
            summary_data = {'executive_summary': basic_summary}
        
        response = {
            'summary_id': f"sum_{uuid.uuid4().hex[:8]}",
            'document_id': doc_id,
            'session_id': session_id,
            'summary_type': summary_type,
            'summary': summary_data,
            'nasa_relevance': analysis_result.get('nasa_analysis', {}) if analysis_result else {},
            'key_findings': analysis_result.get('key_findings', []) if analysis_result else [],
            'impact_assessment': analysis_result.get('impact_assessment', {}) if analysis_result else {},
            'created_at': datetime.now().isoformat()
        }
        
        # Store in session if available
        if session_id and session_id in sessions:
            sessions[session_id]['summaries'][doc_id] = response
        
        return response
        
    except Exception as e:
        logger.error(f"Summarization error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(500, f"Summarization failed: {str(e)}")

@router.get("/health")
async def health_check():
    """Comprehensive health check endpoint"""
    from app.services.ai_analyzer import AdvancedAIAnalyzer
    from app.services.pdf_processor import AdvancedPDFProcessor
    
    health_status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": settings.VERSION,
        "active_sessions": len(sessions),
        "components": {}
    }
    
    # Check AI analyzer
    try:
        ai_analyzer = AdvancedAIAnalyzer()
        health_status['components']['ai_analyzer'] = 'operational'
    except Exception as e:
        health_status['components']['ai_analyzer'] = f'degraded: {str(e)}'
        health_status['status'] = 'degraded'
    
    # Check PDF processor
    try:
        pdf_processor = AdvancedPDFProcessor()
        health_status['components']['pdf_processor'] = 'operational'
    except Exception as e:
        health_status['components']['pdf_processor'] = f'degraded: {str(e)}'
        health_status['status'] = 'degraded'
    
    # System metrics
    health_status['system_metrics'] = {
        'total_documents_processed': sum(len(sess['documents']) for sess in sessions.values()),
        'total_analyses_performed': sum(len(sess['analyses']) for sess in sessions.values()),
        'memory_usage': 'stable'  # Simplified
    }
    
    return health_status

@router.get("/")
async def root():
    """Root endpoint with system information"""
    return {
        "message": "NASA Bioscience Publications Dashboard API",
        "version": settings.VERSION,
        "status": "operational",
        "endpoints": {
            "upload": "POST /api/v1/upload",
            "session_management": "GET/DELETE /api/v1/session/{session_id}",
            "analysis": "POST /api/v1/analyze/mission-impact",
            "summarization": "POST /api/v1/summarize",
            "search": "POST /api/v1/search",
            "results": "GET /api/v1/results/{session_id}",
            "visualizations": "GET /api/v1/visualizations/{session_id}",
            "health": "GET /api/v1/health"
        },
        "documentation": "/docs"
    }

# Helper functions
def calculate_average_relevance(analyses: Dict[str, Any]) -> float:
    """Calculate average NASA relevance score across documents"""
    if not analyses:
        return 0.0
    
    total_score = 0
    count = 0
    
    for analysis in analyses.values():
        nasa_analysis = analysis.get('nasa_analysis', {})
        mission_scores = nasa_analysis.get('mission_relevance', {})
        if mission_scores:
            avg_doc_score = sum(mission_scores.values()) / len(mission_scores)
            total_score += avg_doc_score
            count += 1
    
    return total_score / count if count > 0 else 0.0

def identify_primary_research_areas(analyses: Dict[str, Any]) -> List[str]:
    """Identify primary research areas across session documents"""
    area_counts = {}
    
    for analysis in analyses.values():
        nasa_analysis = analysis.get('nasa_analysis', {})
        research_areas = nasa_analysis.get('research_areas', {})
        
        for area, score in research_areas.items():
            if score > 0.3:
                area_counts[area] = area_counts.get(area, 0) + 1
    
    # Return top 3 research areas
    return sorted(area_counts, key=area_counts.get, reverse=True)[:3]

def generate_session_insights(analyses: Dict[str, Any]) -> Dict[str, Any]:
    """Generate session-level insights from all analyses"""
    if not analyses:
        return {}
    
    total_impact = 0
    mission_coverage = set()
    research_areas = set()
    
    for analysis in analyses.values():
        # Impact scores
        impact_score = analysis.get('impact_assessment', {}).get('overall_impact_score', 0)
        total_impact += impact_score
        
        # Mission coverage
        nasa_analysis = analysis.get('nasa_analysis', {})
        missions = nasa_analysis.get('mission_relevance', {}).keys()
        mission_coverage.update(missions)
        
        # Research areas
        areas = nasa_analysis.get('research_areas', {}).keys()
        research_areas.update(areas)
    
    avg_impact = total_impact / len(analyses) if analyses else 0
    
    return {
        'average_impact_score': avg_impact,
        'mission_coverage': list(mission_coverage),
        'research_area_diversity': len(research_areas),
        'session_quality': 'high' if avg_impact > 0.6 else 'medium' if avg_impact > 0.3 else 'low',
        'recommended_focus_areas': list(research_areas)[:5]
    }

def _extract_search_snippet(text: str, query: str, context_words: int = 10) -> str:
    """Extract search snippet with query highlighted"""
    words = text.split()
    query_words = query.lower().split()
    
    for i, word in enumerate(words):
        if any(qw in word.lower() for qw in query_words):
            start = max(0, i - context_words)
            end = min(len(words), i + context_words + 1)
            snippet = " ".join(words[start:end])
            return f"...{snippet}..."
    
    return text[:100] + "..." if len(text) > 100 else text