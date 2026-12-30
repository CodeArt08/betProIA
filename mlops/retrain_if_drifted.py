"""Relance le pipeline DVC si le dernier rapport Evidently détecte un drift."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def run_pipeline() -> None:
    try:
        subprocess.run(["dvc", "repro"], cwd=str(ROOT_DIR), check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        for script in ("prepare_data.py", "train.py", "evaluate.py", "monitoring.py"):
            subprocess.run([sys.executable, str(ROOT_DIR / "mlops" / script)], cwd=str(ROOT_DIR), check=True)


def main() -> None:
    drift_path = ROOT_DIR / "metrics" / "drift_metrics.json"
    if not drift_path.exists():
        subprocess.run([sys.executable, str(ROOT_DIR / "mlops" / "monitoring.py")], check=True)

    drift = json.loads(drift_path.read_text(encoding="utf-8"))
    if drift.get("needs_retrain"):
        print(f"Drift détecté ({drift.get('drift_share'):.1%}), réentraînement en cours...")
        run_pipeline()
        print("Réentraînement terminé.")
    else:
        print(f"Modèle stable (drift={drift.get('drift_share'):.1%}), rien à relancer.")


if __name__ == "__main__":
    main()
