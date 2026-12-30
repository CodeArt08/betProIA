"""Entraîne plusieurs modèles scikit-learn, suit les runs avec MLflow et exporte models/model.pkl."""
from __future__ import annotations

import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_params() -> dict:
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_tracking_uri(default_uri: str) -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI", default_uri)
    if uri.startswith("file:./"):
        return (ROOT_DIR / uri.removeprefix("file:./")).as_uri()
    return uri


def build_candidates(cfg: dict, seed: int) -> dict[str, Pipeline]:
    hp = cfg["candidates"]
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=hp["logistic_regression"]["C"],
                max_iter=hp["logistic_regression"]["max_iter"],
                random_state=seed,
            )),
        ]),
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=hp["random_forest"]["n_estimators"],
                max_depth=hp["random_forest"]["max_depth"],
                min_samples_split=hp["random_forest"]["min_samples_split"],
                min_samples_leaf=hp["random_forest"]["min_samples_leaf"],
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=hp["gradient_boosting"]["n_estimators"],
                max_depth=hp["gradient_boosting"]["max_depth"],
                learning_rate=hp["gradient_boosting"]["learning_rate"],
                subsample=hp["gradient_boosting"]["subsample"],
                random_state=seed,
            )),
        ]),
    }


def main() -> None:
    params = load_params()
    data_cfg = params["data"]
    train_cfg = params["train"]

    train_df = pd.read_csv(ROOT_DIR / data_cfg["train_path"])
    feature_names = [c for c in train_df.columns if c != "target"]
    X = train_df[feature_names].fillna(0.0).astype(float)
    y = train_df["target"].astype(str)
    feature_medians = {col: float(X[col].median()) for col in feature_names}

    tracking_uri = resolve_tracking_uri(train_cfg["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(train_cfg["experiment_name"])

    n_splits = min(train_cfg["cv_folds"], int(y.value_counts().min()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=train_cfg["random_state"])
    candidates = build_candidates(train_cfg, train_cfg["random_state"])

    results: dict[str, dict] = {}
    best = {"name": "", "score": -1.0, "model": None, "run_id": ""}

    for name, pipeline in candidates.items():
        with mlflow.start_run(run_name=f"train_{name}") as run:
            mlflow.log_params({
                "model_name": name,
                "num_samples": len(X),
                "num_features": len(feature_names),
                **{f"hp_{k}": v for k, v in train_cfg["candidates"][name].items()},
            })

            cv_res = cross_validate(pipeline, X, y, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=-1)
            pipeline.fit(X, y)
            preds = pipeline.predict(X)
            proba = pipeline.predict_proba(X)

            metrics = {
                "cv_accuracy_mean": round(float(cv_res["test_accuracy"].mean()), 4),
                "cv_accuracy_std": round(float(cv_res["test_accuracy"].std()), 4),
                "cv_f1_macro_mean": round(float(cv_res["test_f1_macro"].mean()), 4),
                "train_accuracy": round(float(accuracy_score(y, preds)), 4),
                "train_f1_macro": round(float(f1_score(y, preds, average="macro")), 4),
                "train_log_loss": round(float(log_loss(y, proba, labels=pipeline.classes_)), 4),
            }
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, artifact_path="model", input_example=X.head(3))

            results[name] = {**metrics, "run_id": run.info.run_id}
            print(f"{name}: CV acc={metrics['cv_accuracy_mean']:.4f} (+/- {metrics['cv_accuracy_std']:.4f})")

            if metrics["cv_accuracy_mean"] > best["score"]:
                best = {"name": name, "score": metrics["cv_accuracy_mean"], "model": pipeline, "run_id": run.info.run_id}

    if best["model"] is None:
        raise RuntimeError("Aucun modèle entraîné.")

    model_path = ROOT_DIR / train_cfg["model_output_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(best["model"], f)

    metadata = {
        "model_name": best["name"],
        "model_file": str(train_cfg["model_output_path"]),
        "mlflow_run_id": best["run_id"],
        "mlflow_experiment": train_cfg["experiment_name"],
        "classes": [str(c) for c in best["model"].classes_],
        "feature_names": feature_names,
        "feature_medians": feature_medians,
        "num_features": len(feature_names),
        "num_train_samples": len(X),
        "best_cv_accuracy": best["score"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    (ROOT_DIR / train_cfg["metadata_output_path"]).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_path = ROOT_DIR / train_cfg["metrics_output_path"]
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(
            {
                "best_model": best["name"],
                "best_run_id": best["run_id"],
                "best_cv_accuracy": best["score"],
                "candidates": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Modèle retenu : {best['name']} ({best['score']:.4f}) -> {model_path.name}")


if __name__ == "__main__":
    main()
