import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

FEATURES = [
    "device",
    "load_time_s",
    "hour",
    "is_weekend",
    "is_new_user",
    "price_range",
    "n_pages_viewed",
    "has_coupon",
    "cart_value",
    "utm_source",
]
CATEGORICAL = ["device", "price_range", "utm_source"]

_MODEL = None


def load_model(path: str = "../outputs/models/best_model.pkl"):
    """Load and cache the trained model."""
    global _MODEL
    _MODEL = joblib.load(path)
    return _MODEL


def _preprocess_for_scoring(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    x = df[FEATURES].copy()
    for col in CATEGORICAL:
        encoder = LabelEncoder()
        x[col] = encoder.fit_transform(x[col].astype(str))
    return x


def score_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score session rows with conversion/drop-off probabilities and risk label.
    Risk thresholds are based on drop-off probability:
    - High: >= 0.7
    - Medium: >= 0.4 and < 0.7
    - Low: < 0.4
    """
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()

    x = _preprocess_for_scoring(df)
    conversion_probability = _MODEL.predict_proba(x)[:, 1]
    drop_off_probability = 1.0 - conversion_probability

    scored = df.copy()
    scored["drop_off_probability"] = drop_off_probability
    scored["conversion_probability"] = conversion_probability
    scored["risk_label"] = np.where(
        scored["drop_off_probability"] >= 0.7,
        "High",
        np.where(scored["drop_off_probability"] >= 0.4, "Medium", "Low"),
    )
    return scored


def generate_risk_report(scored_df: pd.DataFrame):
    """Print risk distribution, high-risk device mix, and high-risk exit stages."""
    required = {"risk_label", "device", "exited_at"}
    missing = required.difference(scored_df.columns)
    if missing:
        raise ValueError(f"Missing required columns for report: {sorted(missing)}")

    risk_counts = scored_df["risk_label"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    high_risk_share_by_device = (
        scored_df.assign(is_high_risk=scored_df["risk_label"].eq("High"))
        .groupby("device")["is_high_risk"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )
    top_high_risk_exit_stages = (
        scored_df.loc[scored_df["risk_label"].eq("High"), "exited_at"]
        .value_counts()
        .head(5)
    )

    print("Risk Label Counts")
    print(risk_counts.to_string())
    print("\nHigh-Risk Share by Device (%)")
    print(high_risk_share_by_device.round(2).to_string())
    print("\nTop Exit Stages for High-Risk Sessions")
    print(top_high_risk_exit_stages.to_string())

    return {
        "risk_counts": risk_counts,
        "high_risk_share_by_device": high_risk_share_by_device,
        "top_high_risk_exit_stages": top_high_risk_exit_stages,
    }
