"""Exporte et découpe les matchs historiques depuis SQLite pour l'entraînement et le monitoring."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent

IGNORED_COLS = {"id", "match_id", "created_at", "updated_at", "h2h_last_5_results"}


def load_params() -> dict:
    with open(ROOT_DIR / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def keep_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    target = df["target"].astype(str)
    features = df.drop(columns=["target"]).copy()

    numeric_cols = []
    for col in features.columns:
        series = pd.to_numeric(features[col], errors="coerce")
        if series.notna().any():
            features[col] = series
            numeric_cols.append(col)

    features = features[numeric_cols].dropna(axis=1, how="all")
    for col in features.columns:
        if features[col].isna().any():
            features[col] = features[col].fillna(features[col].median())

    features = features.replace([np.inf, -np.inf], 0.0)
    features["target"] = target.values
    return features


def read_matches_from_db(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "matches" not in tables:
            return pd.DataFrame()

        if "features" in tables:
            sql = """
                SELECT f.*, m.result AS target, m.matchday AS m_matchday,
                       m.line_position AS m_line_position,
                       m.odd_home, m.odd_draw, m.odd_away,
                       m.implied_prob_home, m.implied_prob_draw, m.implied_prob_away
                FROM features f
                INNER JOIN matches m ON m.id = f.match_id
                WHERE m.is_completed = 1 AND m.result IN ('V', 'N', 'D')
                ORDER BY m.id ASC
            """
            df = pd.read_sql_query(sql, conn)
            if not df.empty:
                df = df.drop(columns=[c for c in IGNORED_COLS if c in df.columns])
                if "matchday" not in df.columns and "m_matchday" in df.columns:
                    df["matchday"] = df["m_matchday"]
                if "line_position" not in df.columns and "m_line_position" in df.columns:
                    df["line_position"] = df["m_line_position"]
                df = df.drop(columns=[c for c in ("m_matchday", "m_line_position") if c in df.columns])
                return keep_numeric_features(df)

        sql_basic = """
            SELECT
                COALESCE(odd_home, 2.2) AS odd_home,
                COALESCE(odd_draw, 3.2) AS odd_draw,
                COALESCE(odd_away, 3.1) AS odd_away,
                COALESCE(implied_prob_home, 0.43) AS implied_prob_home,
                COALESCE(implied_prob_draw, 0.29) AS implied_prob_draw,
                COALESCE(implied_prob_away, 0.28) AS implied_prob_away,
                COALESCE(bookmaker_margin, 0.05) AS bookmaker_margin,
                COALESCE(line_position, 1) AS line_position,
                COALESCE(matchday, 1) AS matchday,
                home_team_id,
                away_team_id,
                result AS target
            FROM matches
            WHERE is_completed = 1 AND result IN ('V', 'N', 'D')
            ORDER BY id ASC
        """
        df = pd.read_sql_query(sql_basic, conn)
        return keep_numeric_features(df) if not df.empty else pd.DataFrame()
    finally:
        conn.close()


def generate_fallback_dataset(n_samples: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_samples):
        home_elo = rng.normal(1500, 120)
        away_elo = rng.normal(1500, 120)
        elo_diff = home_elo - away_elo
        logits = np.array([0.35 + elo_diff / 350.0, -0.05 - abs(elo_diff) / 700.0, -0.15 - elo_diff / 350.0])
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()

        rows.append({
            "home_elo": round(float(home_elo), 2),
            "away_elo": round(float(away_elo), 2),
            "elo_diff": round(float(elo_diff), 2),
            "home_form_points": round(float(rng.uniform(0, 15)), 2),
            "away_form_points": round(float(rng.uniform(0, 15)), 2),
            "home_form_goals_scored": round(float(rng.uniform(1, 14)), 2),
            "away_form_goals_scored": round(float(rng.uniform(1, 14)), 2),
            "home_form_goals_conceded": round(float(rng.uniform(1, 14)), 2),
            "away_form_goals_conceded": round(float(rng.uniform(1, 14)), 2),
            "home_attack_strength": round(float(rng.uniform(0.6, 1.5)), 3),
            "away_attack_strength": round(float(rng.uniform(0.6, 1.5)), 3),
            "home_defense_strength": round(float(rng.uniform(0.6, 1.5)), 3),
            "away_defense_strength": round(float(rng.uniform(0.6, 1.5)), 3),
            "home_win_rate": round(float(rng.uniform(0.15, 0.75)), 3),
            "away_win_rate": round(float(rng.uniform(0.15, 0.75)), 3),
            "home_draw_rate": round(float(rng.uniform(0.15, 0.40)), 3),
            "away_draw_rate": round(float(rng.uniform(0.15, 0.40)), 3),
            "home_avg_goals_scored": round(float(rng.uniform(0.7, 2.5)), 3),
            "away_avg_goals_scored": round(float(rng.uniform(0.6, 2.3)), 3),
            "home_avg_goals_conceded": round(float(rng.uniform(0.6, 2.2)), 3),
            "away_avg_goals_conceded": round(float(rng.uniform(0.7, 2.4)), 3),
            "home_xg": round(float(rng.uniform(0.7, 2.5)), 3),
            "away_xg": round(float(rng.uniform(0.6, 2.2)), 3),
            "h2h_home_wins": int(rng.integers(0, 6)),
            "h2h_away_wins": int(rng.integers(0, 6)),
            "h2h_draws": int(rng.integers(0, 5)),
            "line_position": int(rng.integers(1, 11)),
            "matchday": int(rng.integers(1, 39)),
            "target": rng.choice(["V", "N", "D"], p=probs),
        })
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_params()["data"]
    db_path = ROOT_DIR / cfg["db_path"]

    df = read_matches_from_db(db_path)
    source = "sqlite"
    if len(df) < cfg["min_db_samples"]:
        print(f"Peu de données en base ({len(df)}), génération d'un jeu synthétique.")
        df = generate_fallback_dataset(cfg["synthetic_samples"], cfg["random_state"])
        source = "synthetic"
    else:
        print(f"{len(df)} matchs labellisés chargés depuis {db_path.name}")

    dataset_path = ROOT_DIR / cfg["raw_export_path"]
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dataset_path, index=False)

    # Découpage chronologique pour comparer la période de référence et la période récente
    split_idx = int(len(df) * cfg["reference_ratio"])
    ref_df, cur_df = df.iloc[:split_idx], df.iloc[split_idx:]
    ref_df.to_csv(ROOT_DIR / cfg["reference_path"], index=False)
    cur_df.to_csv(ROOT_DIR / cfg["current_path"], index=False)

    train_df, test_df = train_test_split(
        df,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=df["target"] if df["target"].nunique() > 1 else None,
    )
    train_df.to_csv(ROOT_DIR / cfg["train_path"], index=False)
    test_df.to_csv(ROOT_DIR / cfg["test_path"], index=False)

    summary = {
        "source": source,
        "total_rows": len(df),
        "num_features": len(df.columns) - 1,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "reference_rows": len(ref_df),
        "current_rows": len(cur_df),
        "class_distribution": df["target"].value_counts().to_dict(),
    }
    (dataset_path.parent / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Jeux générés : {len(train_df)} train / {len(test_df)} test ({summary['num_features']} features)")


if __name__ == "__main__":
    main()
