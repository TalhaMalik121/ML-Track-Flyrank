"""Shared code for the Lane 2 (Refresh / Content Opportunity Scoring) notebooks.

One place for: loading the starter slice, the label, the feature set, the frozen
ML-07 baseline rule, the held-out-client split, the models and the metrics.
Every notebook from ML-08 on imports this, so all of them report the same numbers.

Seeds are fixed (RANDOM_STATE = 42). Nothing here reads a label-derived column
as a feature: see FORBIDDEN and check_no_leak().
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd

RANDOM_STATE = 42
CSV = "data/raw/content_refresh_anonymized.csv"
REPO_URL = "https://github.com/TalhaMalik121/ML-Track-Flyrank"
LABEL = "is_declining_label"

# ---- feature contract -------------------------------------------------------
NUMERIC = [
    "search_volume", "competition", "cpc", "word_count", "char_count",
    "log_impressions_90d", "log_clicks_90d", "log_sessions_90d", "log_ai_sessions_90d",
    "days_with_impressions", "days_with_sessions",
    "content_age_days", "days_since_last_update",
    "ctr", "avg_position", "engagement_rate", "scroll_rate", "ai_traffic_pct",
    "has_keyword_data", "has_word_count", "has_position",
]
CATEGORICAL = [
    "content_type", "main_intent", "competition_level", "position_tier",
    "impression_tier", "freshness_tier", "age_tier", "word_count_tier",
]
FEATURES_RAW = NUMERIC + CATEGORICAL

# Never features: the label and its sources, same-window 30-day comparisons,
# ids (pseudonyms), and client proxies.
ID_COLUMNS = ["content_id", "client_id"]
CLIENT_PROXIES = ["provider_used", "model_used"]  # which LLM wrote the page: tracks the client, not the page


def forbidden_columns(df: pd.DataFrame) -> set[str]:
    return ({LABEL, "trend_direction", "trend_pct"}
            | {c for c in df.columns if c.endswith(("_last_30d", "_prev_30d"))}
            | set(ID_COLUMNS) | set(CLIENT_PROXIES)
            | {"health_score", "priority_score", "action_type", "refresh_tier"})


def check_no_leak(df: pd.DataFrame, features: list[str] = FEATURES_RAW) -> None:
    bad = set(features) & forbidden_columns(df)
    assert not bad, f"forbidden columns in the feature list: {sorted(bad)}"


# ---- data -------------------------------------------------------------------
def find_repo_root() -> None:
    """cd to the repo root locally, or clone the repo when running in Colab."""
    if "google.colab" in sys.modules and not os.path.exists(CSV):
        repo_dir = "ML-Track-Flyrank"
        if not os.path.isdir(repo_dir):
            subprocess.run(["git", "clone", "--depth", "1", REPO_URL, repo_dir], check=True)
        os.chdir(repo_dir)
    else:
        while not os.path.exists(CSV) and os.path.dirname(os.getcwd()) != os.getcwd():
            os.chdir("..")
    assert os.path.exists(CSV), "starter CSV not found — run from inside the repo"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    df[LABEL] = df["trend_direction"].eq("down").astype(int)
    # missingness follows content_type, so flag it instead of silently filling 0
    df["has_keyword_data"] = df["search_volume"].notna().astype(int)
    df["has_word_count"] = df["word_count"].notna().astype(int)
    df["has_position"] = df["avg_position"].gt(0).astype(int)          # 0 means "no data", not rank 0
    for col, src in [("log_impressions_90d", "impressions_90d"), ("log_clicks_90d", "clicks_90d"),
                     ("log_sessions_90d", "sessions_90d"), ("log_ai_sessions_90d", "ai_sessions_90d")]:
        df[col] = np.log1p(df[src].fillna(0))
    for col in CATEGORICAL:
        df[col] = df[col].fillna("unknown").astype(str)
    return df


def heldout_clients(df: pd.DataFrame) -> set[str]:
    """The ML-03 / ML-07 split: every 5th client in sorted id order is held out."""
    return set(sorted(df["client_id"].unique())[::5])


def design_matrix(df: pd.DataFrame, columns: list[str] | None = None,
                  drop: tuple[str, ...] = ()) -> pd.DataFrame:
    """Numeric features (NaN -> 0, flags carry the missingness) + one-hot categoricals.

    `drop` removes raw features (numeric or categorical) for ablation tests.
    """
    check_no_leak(df)
    numeric = [c for c in NUMERIC if c not in drop]
    categorical = [c for c in CATEGORICAL if c not in drop]
    X = pd.concat([df[numeric].fillna(0).astype(float),
                   pd.get_dummies(df[categorical], prefix=categorical, dtype=float)], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


# ---- the frozen ML-07 baseline ------------------------------------------------
TIER_MEDIAN_CTR = {"top_3": 0.20, "page_1": 0.23, "striking": 0.17, "page_3_5": 0.08, "deep": 0.00}
MIN_IMPRESSIONS = 300


def baseline_score(df: pd.DataFrame) -> pd.Series:
    """ML-07 rule: missed clicks vs position peers (frozen; do not tune)."""
    tier_median = df["position_tier"].map(TIER_MEDIAN_CTR)
    flagged = df["impressions_90d"].ge(MIN_IMPRESSIONS) & tier_median.notna() & df["ctr"].lt(tier_median)
    return ((tier_median - df["ctr"]) / 100 * df["impressions_90d"]).where(flagged, 0.0).round(1)


def baseline_action(df: pd.DataFrame) -> pd.Series:
    flagged = baseline_score(df) > 0
    action = pd.Series("monitor", index=df.index)
    action[flagged & df["days_since_last_update"].gt(90)] = "refresh"
    action[flagged & df["days_since_last_update"].le(90)] = "rewrite_title_meta"
    return action


# ---- models -------------------------------------------------------------------
def make_models() -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, random_state=RANDOM_STATE)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, max_features="sqrt",
            random_state=RANDOM_STATE, n_jobs=-1),
    }


# ---- metrics -------------------------------------------------------------------
def precision_at_k(y: pd.Series, scores, k: int, ids: pd.Series | None = None) -> float:
    """Share of positives in the top k by score; ties broken by content id (reproducible)."""
    frame = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(scores, dtype=float)})
    frame["id"] = np.asarray(ids) if ids is not None else np.arange(len(frame))
    top = frame.sort_values(["s", "id"], ascending=[False, True], kind="mergesort").head(k)
    return float(top["y"].mean())


def score_report(y: pd.Series, scores, ids: pd.Series, ks=(20, 50, 100)) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {f"precision_at_{k}": round(precision_at_k(y, scores, k, ids), 3) for k in ks}
    out["average_precision"] = round(float(average_precision_score(y, scores)), 3)
    out["roc_auc"] = round(float(roc_auc_score(y, scores)), 3)
    return out


# ---- playbook (same logic as ML-10, shared so the capstone reproduces it) -------
HOURS = {"refresh": 2.0, "expand": 2.0, "protect": 1.0, "prune_or_merge_review": 0.75,
         "rewrite_title_meta": 0.5, "monitor": 0.1}


def out_of_fold_scores(df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Random-forest probability for every page from a model that never saw its client."""
    from sklearn.model_selection import GroupKFold
    scores = np.full(len(df), np.nan)
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(df, groups=df["client_id"]):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        X_tr = design_matrix(train)
        X_te = design_matrix(test, columns=X_tr.columns)
        model = make_models()["random_forest"].fit(X_tr, train[LABEL])
        scores[test_idx] = model.predict_proba(X_te)[:, 1]
    return scores


def assign_actions(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Archetype -> (action, primary reason code); first match wins (ML-10 table)."""
    imp, clicks = df["impressions_90d"].fillna(0), df["clicks_90d"].fillna(0)
    tier_median = df["position_tier"].map(TIER_MEDIAN_CTR)
    ctr_below = tier_median.notna() & df["ctr"].lt(tier_median)
    stale = df["days_since_last_update"].gt(90)
    rules = [
        (imp.lt(50), "monitor", "low_volume_noisy_label"),
        (clicks.eq(0) & df["engagement_rate"].fillna(0).eq(0) & df["search_volume"].fillna(0).le(70),
         "prune_or_merge_review", "visible_but_no_clicks_or_demand"),
        (imp.ge(300) & ctr_below & ~stale, "rewrite_title_meta", "ctr_below_position_peers"),
        (imp.ge(300) & stale, "refresh", "stale_with_demand"),
        (df["position_tier"].isin(["top_3", "page_1"]) & imp.ge(3000), "protect", "page_one_asset"),
        (df["position_tier"].isin(["striking", "page_3_5"]) & df["word_count"].lt(2000), "expand", "thin_near_page_one"),
    ]
    action = np.select([c for c, _, _ in rules], [a for _, a, _ in rules], default="monitor")
    reason = np.select([c for c, _, _ in rules], [r for _, _, r in rules], default="no_specific_issue")
    return pd.Series(action, index=df.index), pd.Series(reason, index=df.index)


def capped_top50(frame: pd.DataFrame, sort_col: str, cap: int = 10) -> pd.DataFrame:
    """Top 50 non-monitor pages by sort_col, at most `cap` per client (ties by content id)."""
    ranked = frame[frame["action"].ne("monitor")].sort_values([sort_col, "content_id"], ascending=[False, True]).copy()
    ranked["client_slot"] = ranked.groupby("client_id").cumcount() + 1
    return ranked[ranked["client_slot"] <= cap].head(50)


def queue_summary(frame: pd.DataFrame) -> dict:
    monthly_clicks = frame["clicks_90d"].fillna(0) / 3
    hours = frame["action"].map(HOURS).sum()
    return {"pages": len(frame), "clients": int(frame["client_id"].nunique()),
            "hindsight_precision": round(float(frame[LABEL].mean()), 3),
            "monthly_clicks_at_stake": int(monthly_clicks.sum()),
            "click_equiv_value_usd_per_month": round(float((monthly_clicks * frame["cpc"].fillna(0)).sum()), 2),
            "editor_hours": round(float(hours), 1)}
