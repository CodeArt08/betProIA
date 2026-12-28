"""Génère le rapport de dérive (data drift) avec Evidently AI et un relevé des métriques serveur."""
from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_params() -> dict:
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_infra_metrics() -> dict:
    model_path = ROOT_DIR / "models" / "model.pkl"
    db_path = ROOT_DIR / "backend" / "data" / "bet261_prediction.db"
    infra = {
        "model_exists": model_path.exists(),
        "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3) if model_path.exists() else 0.0,
        "db_exists": db_path.exists(),
        "db_size_mb": round(db_path.stat().st_size / (1024 * 1024), 3) if db_path.exists() else 0.0,
    }
    try:
        import psutil

        infra.update({
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "memory_percent": psutil.virtual_memory().percent,
            "disk_percent": psutil.disk_usage(str(ROOT_DIR)).percent,
        })
    except ImportError:
        pass
    return infra


def run_evidently(reference_df: pd.DataFrame, current_df: pd.DataFrame, html_path: Path) -> dict:
    """Compatible avec Evidently 0.7+ et les anciennes versions 0.4–0.6."""
    total_cols = max(len(reference_df.columns), 1)
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        snapshot = Report(metrics=[DataDriftPreset()]).run(
            reference_data=reference_df,
            current_data=current_df,
        )
        snapshot.save_html(str(html_path))

        drifted_cols, drift_share, dataset_drift = 0, 0.0, False
        for metric in snapshot.dict().get("metrics", []):
            value = metric.get("value")
            if "DriftedColumnsCount" in str(metric.get("metric_id", "")) and isinstance(value, dict):
                drifted_cols = int(value.get("count", 0))
                drift_share = float(value.get("share", 0.0))
                dataset_drift = drift_share >= 0.5
                break

        return {
            "evidently_version": "0.7+",
            "dataset_drift": dataset_drift,
            "drift_share": round(drift_share, 4),
            "drifted_columns": drifted_cols,
            "total_columns": total_cols,
        }
    except ImportError:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df, current_data=current_df)
        report.save_html(str(html_path))

        drifted_cols, drift_share, dataset_drift = 0, 0.0, False
        for metric in report.as_dict().get("metrics", []):
            res = metric.get("result", {})
            if "dataset_drift" in res:
                dataset_drift = bool(res.get("dataset_drift", False))
                drift_share = float(res.get("share_of_drifted_columns", 0.0))
                drifted_cols = int(res.get("number_of_drifted_columns", 0))
                total_cols = int(res.get("number_of_columns", total_cols))
                break

        return {
            "evidently_version": "0.4-0.6",
            "dataset_drift": dataset_drift,
            "drift_share": round(drift_share, 4),
            "drifted_columns": drifted_cols,
            "total_columns": total_cols,
        }


def main() -> None:
    params = load_params()
    data_cfg, train_cfg, mon_cfg = params["data"], params["train"], params["monitor"]

    ref_df = pd.read_csv(ROOT_DIR / data_cfg["reference_path"])
    cur_df = pd.read_csv(ROOT_DIR / data_cfg["current_path"])

    model_path = ROOT_DIR / train_cfg["model_output_path"]
    meta_path = ROOT_DIR / train_cfg["metadata_output_path"]
    current_accuracy = None

    if model_path.exists() and meta_path.exists():
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        cols = [c for c in metadata["feature_names"] if c in ref_df.columns and c in cur_df.columns]
        if cols:
            ref_df = ref_df[cols + ["target"]].copy()
            cur_df = cur_df[cols + ["target"]].copy()
            ref_df["prediction"] = model.predict(ref_df[cols].fillna(0.0).astype(float))
            cur_df["prediction"] = model.predict(cur_df[cols].fillna(0.0).astype(float))
            current_accuracy = round(
                float((cur_df["target"].astype(str) == cur_df["prediction"].astype(str)).mean()),
                4,
            )

    html_path = ROOT_DIR / mon_cfg["report_html_path"]
    html_path.parent.mkdir(parents=True, exist_ok=True)
    drift_stats = run_evidently(ref_df, cur_df, html_path)

    threshold = float(mon_cfg["drift_share_threshold"])
    needs_retrain = bool(drift_stats["dataset_drift"] or drift_stats["drift_share"] >= threshold)

    drift_metrics = {
        "dataset_drift": drift_stats["dataset_drift"],
        "drift_share": drift_stats["drift_share"],
        "drifted_columns": drift_stats["drifted_columns"],
        "total_columns": drift_stats["total_columns"],
        "drift_threshold": threshold,
        "needs_retrain": needs_retrain,
        "current_accuracy": current_accuracy,
    }
    metrics_path = ROOT_DIR / mon_cfg["metrics_output_path"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(drift_metrics, indent=2), encoding="utf-8")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_rows": len(ref_df),
        "current_rows": len(cur_df),
        "evidently_version": drift_stats["evidently_version"],
        "drift": drift_metrics,
        "infra": collect_infra_metrics(),
        "report_html": mon_cfg["report_html_path"],
    }
    (ROOT_DIR / mon_cfg["summary_json_path"]).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Rapport généré ({html_path.name}) | drift={drift_metrics['drift_share']:.1%} "
        f"({drift_metrics['drifted_columns']}/{drift_metrics['total_columns']}) | retrain={needs_retrain}"
    )


if __name__ == "__main__":
    main()
