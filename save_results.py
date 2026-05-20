"""
Run this script in a new notebook cell to save your trained model and results.
Usage: Just copy-paste this into a new cell and run it.
"""
import torch
import os
import json
from datetime import datetime

SAVE_DIR = "./saved_results"
os.makedirs(SAVE_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# 1. Save model weights
model_path = os.path.join(SAVE_DIR, f"hybrid_qcnn_{timestamp}.pth")
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': EPOCHS,
}, model_path)
print(f"✅ Model saved: {model_path}")

# 2. Save test results
results = {
    "timestamp": timestamp,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": 5e-5,
    "test_auc": float(test_auc),
    "test_acc": float(test_acc),
    "device": str(DEVICE),
}

results_path = os.path.join(SAVE_DIR, f"results_{timestamp}.json")
with open(results_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"✅ Results saved: {results_path}")

# 3. Print summary
print(f"\n{'='*50}")
print(f"  TRAINING COMPLETE - RESULTS SAVED")
print(f"{'='*50}")
print(f"  Test AUC:  {test_auc:.4f}")
print(f"  Test Acc:  {test_acc:.4f}")
print(f"  Model:     {model_path}")
print(f"  Results:   {results_path}")
print(f"{'='*50}")
