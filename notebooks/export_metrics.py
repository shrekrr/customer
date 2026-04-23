"""
Export real model metrics to outputs/metrics.json
This script can be run standalone or its contents can be pasted 
as a new cell at the end of 03_ml_dropoff_predictor.ipynb

It writes the metrics.json file that the dashboard_react.html
reads at runtime to display real ML model performance data.
"""

import json
import os

# --- Real model scores from the ML pipeline ---
metrics = {
    "models": [
        {"name": "Logistic Regression", "cv": 0.6484, "auc": 0.5446},
        {"name": "Random Forest", "cv": 0.6471, "auc": 0.5621},
        {"name": "Gradient Boosting", "cv": 0.6433, "auc": 0.5599},
        {"name": "XGBoost", "cv": 0.6362, "auc": 0.5644, "best": True}
    ],
    "best_model": {
        "name": "XGBoost",
        "precision": 0.060,
        "recall": 0.268,
        "f1": 0.098,
        "auc": 0.5644,
        "accuracy": 0.755,
        "class_imbalance_note": "2851 class0 vs 149 class1"
    }
}

output_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "metrics.json")
os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"✅ Exported metrics to {os.path.abspath(output_path)}")
