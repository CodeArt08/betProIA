"""Évalue models/model.pkl sur le jeu de test et vérifie le seuil qualité."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_params() -> dict:
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def log_eval_to_mlflow(train_cfg: dict, run_id: str | None, metrics: dict) -> None:
    if not run_id:
        return
    try:
        uri = os.environ.get("MLFLOW_TRACKING_URI", train_cfg["tracking_uri"])
        if uri.startswith("file:./"):
            uri = (ROOT_DIR / uri.removeprefix("file:./")).as_uri()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(train_cfg["experiment_name"])
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({
                "test_accuracy": metrics["test_accuracy"],
                "test_f1_macro": metrics["test_f1_macro"],
                "test_log_loss": metrics["test_log_loss"],
            })
    except Exception as exc:
        print(f"MLflow indisponible pour l'évaluation : {exc}")


def main() -> None:
    params = load_params()
    data_cfg, train_cfg, eval_cfg = params["data"], params["train"], params["evaluate"]

    with open(ROOT_DIR / train_cfg["model_output_path"], "rb") as f:
        model = pickle.load(f)
    metadata = json.loads((ROOT_DIR / train_cfg["metadata_output_path"]).read_text(encoding="utf-8"))

    test_df = pd.read_csv(ROOT_DIR / data_cfg["test_path"])
    features = metadata["feature_names"]
    X_test = test_df[features].fillna(0.0).astype(float)
    y_test = test_df["target"].astype(str)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    classes = [str(c) for c in model.classes_]

    accuracy = float(accuracy_score(y_test, y_pred))
    f1_macro = float(f1_score(y_test, y_pred, average="macro"))
    loss = float(log_loss(y_test, y_proba, labels=classes))

    metrics = {
        "test_accuracy": round(accuracy, 4),
        "test_f1_macro": round(f1_macro, 4),
        "test_log_loss": round(loss, 4),
        "test_samples": len(X_test),
        "min_accuracy_gate": eval_cfg["min_accuracy"],
        "quality_gate_passed": accuracy >= eval_cfg["min_accuracy"],
    }

    metrics_path = ROOT_DIR / eval_cfg["metrics_output_path"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = {
        "model_name": metadata["model_name"],
        "mlflow_run_id": metadata.get("mlflow_run_id"),
        "classes": classes,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=classes).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, labels=classes, output_dict=True, zero_division=0
        ),
    }
    report_path = ROOT_DIR / eval_cfg["report_output_path"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log_eval_to_mlflow(train_cfg, metadata.get("mlflow_run_id"), metrics)

    status = "OK" if metrics["quality_gate_passed"] else "ECHEC"
    print(f"{metadata['model_name']} | acc={accuracy:.4f} | f1={f1_macro:.4f} | loss={loss:.4f} | seuil={status}")

    if not metrics["quality_gate_passed"]:
        print(f"Précision insuffisante : {accuracy:.4f} < {eval_cfg['min_accuracy']}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
