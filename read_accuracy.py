import json
import os

metrics_path = "/home/dhairya/Conc_project/trained_models/best_model_metrics.json"

if not os.path.exists(metrics_path):
    print("best_model_metrics.json not found!")
    exit()

with open(metrics_path, "r") as f:
    metrics = json.load(f)

print("\n=== BEST MODEL METRICS ===")
print(f"Best Validation Accuracy : {metrics['best_val_acc'] * 100:.2f}%")
print(f"Best Validation Loss     : {metrics['best_val_loss']:.4f}")
print(f"Achieved at Epoch        : {metrics['epoch']}")
