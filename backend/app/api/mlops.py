"""Routes MLOps : prédiction via model.pkl, suivi MLflow, monitoring Evidently et réentraînement."""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from loguru import logger
from pydantic import BaseModel, Field

from app.core.config import settings

router = APIRouter()

ROOT_DIR = settings.BASE_DIR
MODEL_PATH = Path(os.environ.get("MODEL_PKL_PATH", str(ROOT_DIR / "models" / "model.pkl")))
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
TRAIN_METRICS_PATH = ROOT_DIR / "metrics" / "train_metrics.json"
EVAL_METRICS_PATH = ROOT_DIR / "metrics" / "eval_metrics.json"
DRIFT_METRICS_PATH = ROOT_DIR / "metrics" / "drift_metrics.json"
DRIFT_SUMMARY_PATH = ROOT_DIR / "reports" / "evidently_summary.json"
DRIFT_REPORT_HTML_PATH = ROOT_DIR / "reports" / "evidently_drift_report.html"

STARTED_AT = time.time()
_model_cache: Any = None
_model_mtime: float = 0.0
_metadata_cache: Dict[str, Any] = {}


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Lecture JSON impossible ({path.name}): {exc}")
        return None


def get_sklearn_model():
    """Charge models/model.pkl et recharge automatiquement si le fichier est remplacé."""
    global _model_cache, _model_mtime, _metadata_cache
    if not MODEL_PATH.exists():
        return None, {}
    mtime = MODEL_PATH.stat().st_mtime
    if _model_cache is None or mtime != _model_mtime:
        with open(MODEL_PATH, "rb") as f:
            _model_cache = pickle.load(f)
        _model_mtime = mtime
        _metadata_cache = _read_json(METADATA_PATH) or {}
        logger.info(f"Modèle chargé : {MODEL_PATH.name} ({_metadata_cache.get('model_name', 'sklearn')})")
    return _model_cache, _metadata_cache


def _infra_snapshot() -> Dict[str, Any]:
    db_path = ROOT_DIR / "backend" / "data" / "bet261_prediction.db"
    info: Dict[str, Any] = {
        "uptime_seconds": round(time.time() - STARTED_AT, 1),
        "model_file_exists": MODEL_PATH.exists(),
        "model_size_mb": round(MODEL_PATH.stat().st_size / (1024 * 1024), 3) if MODEL_PATH.exists() else 0.0,
        "db_file_exists": db_path.exists(),
        "db_size_mb": round(db_path.stat().st_size / (1024 * 1024), 3) if db_path.exists() else 0.0,
    }
    try:
        import psutil

        info.update({
            "cpu_percent": psutil.cpu_percent(interval=0.05),
            "memory_percent": psutil.virtual_memory().percent,
            "disk_percent": psutil.disk_usage(str(ROOT_DIR)).percent,
        })
    except ImportError:
        pass
    return info


class PredictRequest(BaseModel):
    features: Dict[str, float] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    model_name: str
    mlflow_run_id: Optional[str] = None
    predicted_result: str
    confidence: float
    probabilities: Dict[str, float]
    features_provided: int
    features_expected: int


@router.get("/status")
async def get_mlops_status():
    model, metadata = get_sklearn_model()
    return {
        "pipeline_steps": {
            "1_training": {
                "dvc_configured": (ROOT_DIR / "dvc.yaml").exists(),
                "dvc_locked": (ROOT_DIR / "dvc.lock").exists(),
                "model_pkl_ready": model is not None,
                "best_model": metadata.get("model_name"),
                "mlflow_run_id": metadata.get("mlflow_run_id"),
                "trained_at": metadata.get("trained_at"),
            },
            "2_code_serving": {
                "framework": "FastAPI",
                "model_path": MODEL_PATH.name,
                "loaded": model is not None,
                "num_features": metadata.get("num_features", 0),
                "classes": metadata.get("classes", []),
            },
            "3_cicd": {
                "workflow_file": ".github/workflows/ci-cd.yml",
                "configured": (ROOT_DIR / ".github" / "workflows" / "ci-cd.yml").exists(),
            },
            "4_build_docker": {
                "docker_compose": (ROOT_DIR / "docker-compose.yml").exists(),
                "backend_dockerfile": (ROOT_DIR / "backend" / "Dockerfile").exists(),
                "frontend_dockerfile": (ROOT_DIR / "frontend" / "Dockerfile").exists(),
            },
            "5_deploy_aws_ecs": {
                "task_definition": (ROOT_DIR / "deploy" / "aws" / "task-definition.json").exists(),
                "deploy_script_ps1": (ROOT_DIR / "deploy" / "aws" / "deploy-ecs.ps1").exists(),
                "deploy_script_sh": (ROOT_DIR / "deploy" / "aws" / "deploy-ecs.sh").exists(),
            },
            "6_monitor_evidently": {
                "report_available": DRIFT_REPORT_HTML_PATH.exists(),
                "report_url": "/api/mlops/monitoring/report",
                "summary": _read_json(DRIFT_SUMMARY_PATH),
                "metrics": _read_json(DRIFT_METRICS_PATH),
            },
        },
        "train_metrics": _read_json(TRAIN_METRICS_PATH),
        "eval_metrics": _read_json(EVAL_METRICS_PATH),
        "infra": _infra_snapshot(),
    }


@router.get("/model")
async def get_model_info():
    model, metadata = get_sklearn_model()
    if model is None:
        raise HTTPException(status_code=404, detail="models/model.pkl introuvable. Lancez dvc repro.")
    return {
        "metadata": metadata,
        "train_metrics": _read_json(TRAIN_METRICS_PATH),
        "eval_metrics": _read_json(EVAL_METRICS_PATH),
    }


@router.post("/predict", response_model=PredictResponse)
async def predict_with_model_pkl(payload: PredictRequest):
    model, metadata = get_sklearn_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible.")

    features: List[str] = metadata.get("feature_names", [])
    medians: Dict[str, float] = metadata.get("feature_medians", {})
    row = {col: float(payload.features.get(col, medians.get(col, 0.0))) for col in features}
    proba = model.predict_proba(pd.DataFrame([row], columns=features))[0]

    classes = [str(c) for c in model.classes_]
    probs = {cls: round(float(p), 4) for cls, p in zip(classes, proba)}
    pred_idx = int(proba.argmax())
    predicted = classes[pred_idx]

    try:
        from app.main import MLOPS_PREDICTIONS_COUNTER
        MLOPS_PREDICTIONS_COUNTER.labels(predicted_class=predicted).inc()
    except Exception:
        pass

    return PredictResponse(
        model_name=metadata.get("model_name", "sklearn-pipeline"),
        mlflow_run_id=metadata.get("mlflow_run_id"),
        predicted_result=predicted,
        confidence=round(float(proba[pred_idx]), 4),
        probabilities=probs,
        features_provided=sum(1 for col in features if col in payload.features),
        features_expected=len(features),
    )


@router.get("/experiments")
async def list_mlflow_experiments(limit: int = 10):
    try:
        import mlflow

        uri = os.environ.get("MLFLOW_TRACKING_URI", (ROOT_DIR / "mlruns").as_uri())
        if uri.startswith("file:./"):
            uri = (ROOT_DIR / uri.removeprefix("file:./")).as_uri()
        mlflow.set_tracking_uri(uri)
        exp = mlflow.get_experiment_by_name("betpro-match-prediction")
        if exp is None:
            return {"tracking_uri": uri, "experiment": None, "runs": []}

        runs_df = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["start_time DESC"],
            max_results=limit,
        )
        runs = []
        for _, row in runs_df.iterrows():
            runs.append({
                "run_id": row.get("run_id"),
                "run_name": row.get("tags.mlflow.runName"),
                "status": row.get("status"),
                "start_time": str(row.get("start_time")),
                "metrics": {
                    k.removeprefix("metrics."): round(float(v), 4)
                    for k, v in row.items()
                    if k.startswith("metrics.") and pd.notna(v)
                },
                "params": {
                    k.removeprefix("params."): str(v)
                    for k, v in row.items()
                    if k.startswith("params.") and pd.notna(v)
                },
            })
        return {"tracking_uri": uri, "experiment": exp.name, "runs": runs}
    except Exception as exc:
        return {"error": str(exc), "runs": []}


@router.get("/monitoring/summary")
async def get_monitoring_summary():
    summary = _read_json(DRIFT_SUMMARY_PATH)
    if summary is None:
        raise HTTPException(status_code=404, detail="Aucun résumé disponible. Lancez POST /api/mlops/monitoring/run.")
    summary["infra"] = _infra_snapshot()
    return summary


@router.get("/monitoring/report", response_class=HTMLResponse)
async def get_monitoring_report_html():
    if not DRIFT_REPORT_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="Rapport HTML introuvable.")
    return HTMLResponse(content=DRIFT_REPORT_HTML_PATH.read_text(encoding="utf-8"))


@router.post("/monitoring/run")
async def run_monitoring():
    script = ROOT_DIR / "mlops" / "monitoring.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=proc.stderr or proc.stdout)
    return {"status": "ok", "output": proc.stdout.strip(), "summary": _read_json(DRIFT_SUMMARY_PATH)}


@router.post("/retrain")
async def trigger_retrain():
    global _model_mtime
    outputs = []
    for name in ("prepare_data.py", "train.py", "evaluate.py", "monitoring.py"):
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "mlops" / name)],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"{name} : {proc.stderr or proc.stdout}")
        outputs.append(proc.stdout.strip())

    _model_mtime = 0.0
    _, metadata = get_sklearn_model()
    return {
        "status": "retrained",
        "model": metadata.get("model_name"),
        "mlflow_run_id": metadata.get("mlflow_run_id"),
        "eval_metrics": _read_json(EVAL_METRICS_PATH),
        "drift_metrics": _read_json(DRIFT_METRICS_PATH),
        "logs": outputs,
    }
