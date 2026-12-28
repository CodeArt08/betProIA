"""Main FastAPI application."""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from loguru import logger
import sys
import asyncio
import time
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

from app.core.config import settings, ensure_directories
from app.core.database import init_db
from app.api import api_router
from app.core.socket_manager import sio_app

# Prometheus MLOps & Infra metrics
HTTP_REQUESTS_TOTAL = Counter(
    "betpro_http_requests_total",
    "Total HTTP requests handled by FastAPI",
    ["method", "path", "status"],
)
HTTP_REQUEST_DURATION = Histogram(
    "betpro_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)
MLOPS_PREDICTIONS_COUNTER = Counter(
    "betpro_mlops_predictions_total",
    "Total predictions served from models/model.pkl",
    ["predicted_class"],
)
MLOPS_DRIFT_SHARE_GAUGE = Gauge(
    "betpro_data_drift_share",
    "Latest Evidently AI share of drifted columns",
)
MLOPS_MODEL_ACCURACY_GAUGE = Gauge(
    "betpro_model_test_accuracy",
    "Latest evaluated test accuracy of models/model.pkl",
)


if sys.platform.startswith("win"):
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    except Exception:
        pass


# Configure logging
logger.remove()
logger.add(
    sys.stdout,
    level=settings.LOG_LEVEL,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)
logger.add(
    settings.LOGS_DIR / "app_{time:YYYY-MM-DD}.log",
    rotation="00:00",
    retention="30 days",
    level=settings.LOG_LEVEL
)


def create_application() -> FastAPI:
    """Create and configure the FastAPI application."""
    
    # Ensure directories exist
    ensure_directories()
    
    app = FastAPI(
        title="Bet261 Prediction Engine",
        description="Autonomous AI Prediction Engine for Bet261 Virtual Spanish League",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc"
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def prometheus_metrics_middleware(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start
        path = request.url.path
        if path != "/metrics":
            HTTP_REQUESTS_TOTAL.labels(
                method=request.method,
                path=path,
                status=str(response.status_code),
            ).inc()
            HTTP_REQUEST_DURATION.labels(method=request.method, path=path).observe(duration)
        return response
    
    # Include API routes
    app.include_router(api_router, prefix="/api")
    
    # Mount Socket.IO
    app.mount("/socket.io", sio_app)
    
    @app.on_event("startup")
    async def startup_event():
        """Run on application startup."""
        logger.info("Starting Bet261 Prediction Engine...")
        
        # Initialize database
        try:
            init_db()
            logger.info("Database initialized")
        except Exception as e:
            logger.warning(f"Database initialization failed: {e}")
        
        # Load saved models
        try:
            from app.services.continuous_learning import ContinuousLearningEngine
            engine = ContinuousLearningEngine()
            engine.load_models()
            logger.info("ML models loaded")
        except Exception as e:
            logger.warning(f"Could not load models: {e}")
        
        # Moteur temps réel
        try:
            from app.services.realtime_engine import get_engine
            from app.core.database import SessionLocal
            
            rt_engine = get_engine()
            rt_engine.start()
            logger.info("Real-Time Engine started")
            
            # Load historical results into RAM
            db = SessionLocal()
            try:
                from app.models import Match
                matches = db.query(Match).filter(
                    Match.is_completed == True,
                    Match.result != None
                ).order_by(Match.matchday).all()
                
                results = [m.result for m in matches if m.result]
                results_by_line = {}
                results_by_hour = {}
                score_counts = {}
                
                for m in matches:
                    if not m.result:
                        continue
                    lp = getattr(m, 'line_position', 1) or 1
                    if lp not in results_by_line:
                        results_by_line[lp] = []
                    results_by_line[lp].append(m.result)
                    if m.score_home is not None and m.score_away is not None:
                        sk = f"{m.score_home}-{m.score_away}"
                        score_counts[sk] = score_counts.get(sk, 0) + 1
                
                rt_engine.load_historical_results(
                    results=results,
                    results_by_line=results_by_line,
                    results_by_hour=results_by_hour,
                    score_counts=score_counts,
                )
                logger.info(f"Loaded {len(results)} historical results into RT engine")
            finally:
                db.close()
                
        except Exception as e:
            logger.warning(f"Real-Time Engine initialization warning: {e}")
            
        # Orchestrateur désactivé : le scraping se lance à la demande via l'API
        logger.info("Orchestrator disabled - manual scraping control enabled")
            
        logger.info("Application started successfully")
    
    @app.on_event("shutdown")
    async def shutdown_event():
        """Run on application shutdown."""
        logger.info("Shutting down Bet261 Prediction Engine...")
    
    @app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "name": "Bet261 Prediction Engine",
            "version": "1.0.0",
            "status": "running",
            "docs": "/docs"
        }
    
    @app.get("/health")
    async def health_check():
        """Health check endpoint (used by Docker & AWS ECS)."""
        from app.api.mlops import get_sklearn_model
        model, metadata = get_sklearn_model()
        return {
            "status": "healthy",
            "model_pkl_loaded": model is not None,
            "model_name": metadata.get("model_name"),
        }

    @app.get("/metrics")
    async def prometheus_metrics():
        """Prometheus metrics endpoint for infra & ML monitoring."""
        import json
        eval_path = settings.BASE_DIR / "metrics" / "eval_metrics.json"
        drift_path = settings.BASE_DIR / "metrics" / "drift_metrics.json"
        if eval_path.exists():
            try:
                data = json.loads(eval_path.read_text(encoding="utf-8"))
                MLOPS_MODEL_ACCURACY_GAUGE.set(float(data.get("test_accuracy", 0.0)))
            except Exception:
                pass
        if drift_path.exists():
            try:
                data = json.loads(drift_path.read_text(encoding="utf-8"))
                MLOPS_DRIFT_SHARE_GAUGE.set(float(data.get("drift_share", 0.0)))
            except Exception:
                pass
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
    
    return app


# Create application instance
app = create_application()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG
    )
