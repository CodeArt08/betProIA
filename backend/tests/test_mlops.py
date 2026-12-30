"""Tests de fumée pour le modèle model.pkl et les endpoints MLOps."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "model_pkl_loaded" in data


def test_metrics():
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "betpro_http_requests_total" in res.text


def test_mlops_status():
    res = client.get("/api/mlops/status")
    assert res.status_code == 200
    steps = res.json()["pipeline_steps"]
    assert steps["1_training"]["dvc_configured"] is True
    assert steps["3_cicd"]["configured"] is True
    assert steps["4_build_docker"]["docker_compose"] is True
    assert steps["5_deploy_aws_ecs"]["task_definition"] is True


def test_predict_with_model_pkl():
    assert (ROOT_DIR / "models" / "model.pkl").exists()
    meta = json.loads((ROOT_DIR / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    sample = {k: float(v) for k, v in list(meta["feature_medians"].items())[:5]}

    res = client.post("/api/mlops/predict", json={"features": sample})
    assert res.status_code == 200
    body = res.json()
    assert body["predicted_result"] in meta["classes"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.02


def test_monitoring_summary_and_report():
    summary_res = client.get("/api/mlops/monitoring/summary")
    assert summary_res.status_code == 200
    assert "drift_share" in summary_res.json()["drift"]

    report_res = client.get("/api/mlops/monitoring/report")
    assert report_res.status_code == 200
    assert "html" in report_res.text.lower()
