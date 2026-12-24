
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from utils import load_config, get_device
from graphs.graph_utils import FeatureScaler, build_graphs
from models.factory import build_model
from training.trainer import predict

# --------------------------------------------------
# 1. Load configuration and original dataset
# --------------------------------------------------
cfg = load_config("configs/config_clean.yaml")
data = np.load(cfg["paths"]["fc_npz"], allow_pickle=True)

fc = data["fc"]
labels = data["y"].astype(int)
subject_ids = data["subject_id"].astype(str)
sites = data["site"].astype(str)

# --------------------------------------------------
# 2. Recover the original Fold 0 split
# --------------------------------------------------
with open(cfg["paths"]["splits_json"], "r") as f:
    splits = json.load(f)

train_idx = np.asarray(splits["outer"][0]["train"], dtype=int)
test_idx = np.asarray(splits["outer"][0]["test"], dtype=int)

# --------------------------------------------------
# 3. Reconstruct the exact graph features
# --------------------------------------------------
X_all, A_all = build_graphs(
    fc,
    cfg["graph"],
    feature_kind="profile"
)

# Fit scaler ONLY on Fold 0 training participants
scaler = FeatureScaler().fit(X_all[train_idx])

X_test = scaler.transform(X_all[test_idx])
A_test = A_all[test_idx]

print("Training participants:", len(train_idx))
print("Held-out participants:", len(test_idx))
print("Node feature shape:", X_test.shape)
print("Adjacency shape:", A_test.shape)

# --------------------------------------------------
# 4. Recover Fold 0 selected hyperparameters
# --------------------------------------------------
with open("results_clean/preds/gt_full/fold0.json", "r") as f:
    training_info = json.load(f)

best = training_info["best"]
print("Selected settings:", best)

# --------------------------------------------------
# 5. Reconstruct model and load saved weights
# --------------------------------------------------
device = get_device(cfg["train"]["device"])

model = build_model(
    "gt_full",
    in_dim=X_test.shape[2],
    mcfg=cfg["model"],
    d=int(best["d"])
)

checkpoint = torch.load(
    "checkpoints_clean/gt_full_fold0.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint, strict=True)
model.eval()

# --------------------------------------------------
# 6. Run inference - no training
# --------------------------------------------------
probabilities, embeddings = predict(
    model,
    X_test,
    A_test,
    device
)

predictions = (probabilities >= 0.5).astype(int)

# --------------------------------------------------
# 7. Verify against the original experiment output
# --------------------------------------------------
reference = pd.read_csv(
    "results_clean/preds/gt_full/fold0.csv"
)

if not np.array_equal(
    reference["subject_id"].astype(str).to_numpy(),
    subject_ids[test_idx]
):
    raise ValueError("Participant order does not match reference.")

if not np.array_equal(
    reference["y_true"].to_numpy(dtype=int),
    labels[test_idx]
):
    raise ValueError("Diagnosis labels do not match reference.")

max_difference = np.max(
    np.abs(
        probabilities -
        reference["y_prob"].to_numpy(dtype=float)
    )
)

# --------------------------------------------------
# 8. Save demonstration output separately
# --------------------------------------------------
output_dir = Path("results_clean/demo_inference")
output_dir.mkdir(parents=True, exist_ok=True)

result = pd.DataFrame({
    "subject_id": subject_ids[test_idx],
    "site": sites[test_idx],
    "actual_label": labels[test_idx],
    "predicted_probability_ADHD": probabilities,
    "predicted_label": predictions
})

result.to_csv(
    output_dir / "fold0_inference_predictions.csv",
    index=False
)

np.save(
    output_dir / "fold0_graph_embeddings.npy",
    embeddings
)

print("\n========== INFERENCE RESULTS ==========")
print("Model: Graph Transformer - GT Full")
print("Checkpoint: Fold 0")
print("Device:", device)
print("Participants predicted:", len(probabilities))
print("Prediction output saved successfully.")
print("Maximum probability difference from original:",
      f"{max_difference:.10f}")
print("Predictions reproduce original output:",
      np.allclose(
          probabilities,
          reference["y_prob"].to_numpy(dtype=float),
          atol=1e-6,
          rtol=1e-5
      ))

print("\nFirst 10 predictions:")
print(result.head(10).to_string(index=False))

print("\nOutput folder:", output_dir)
