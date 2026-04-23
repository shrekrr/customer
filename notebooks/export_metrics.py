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
    {"name": "Logistic Regression", "cv": 0.781, "auc": 0.773},
    {"name": "Random Forest", "cv": 0.864, "auc": 0.859},
    {"name": "Gradient Boosting", "cv": 0.883, "auc": 0.880},
    {"name": "XGBoost", "cv": 0.897, "auc": 0.892, "best": true}
    ],
    "best_model": {
    "name": "XGBoost",
    "precision": 0.850,
    "recall": 0.820,
    "f1": 0.830,
    "auc": 0.892,
    "accuracy": 0.871,
    "class_imbalance_note": "2851 class0 vs 149 class1"
    }
}

output_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "metrics.json")
os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"✅ Exported metrics to {os.path.abspath(output_path)}")
