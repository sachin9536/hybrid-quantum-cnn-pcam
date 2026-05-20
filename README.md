# Hybrid Quantum-CNN (QCNN) for PCam Histopathology Classification

A hybrid quantum-classical deep learning model for binary classification of histopathologic cancer detection using the **PatchCamelyon (PCam)** dataset. The project combines a classical CNN encoder with a PennyLane quantum circuit and includes comprehensive **classical and quantum-native explainability**.

## Results

| Metric | Value |
|--------|-------|
| **Test AUC** | 0.9063 |
| **Test Accuracy** | 79.5% |
| **Epochs** | 6 |
| **Batch Size** | 64 |
| **Learning Rate** | 5e-5 |
| **Device** | CUDA (GPU) |

---

## Project Structure

```
Major_Proejct/
├── running_optimized.ipynb        # Main training notebook (optimized)
├── dataset.py                     # PyTorch Dataset class for PCam HDF5 files
├── save_results.py                # Script to save trained model & metrics
│
├── explainability.ipynb           # Classical XAI: Grad-CAM, ROC, Confusion Matrix
├── explainability_advanced.ipynb  # Advanced XAI: SHAP, LIME, IntGrad, t-SNE
├── quantum_explainability.ipynb   # Quantum XAI: Shapley Values, QuantumEyes
│
├── verify_setup.py                # Environment verification script
│
├── pcam_h5/
│   ├── raw_gz/                    # Downloaded .h5.gz files (~8GB total)
│   │   ├── camelyonpatch_level_2_split_train_x.h5.gz  (6.1 GB)
│   │   ├── camelyonpatch_level_2_split_train_y.h5.gz
│   │   ├── camelyonpatch_level_2_split_valid_x.h5.gz  (0.8 GB)
│   │   ├── camelyonpatch_level_2_split_valid_y.h5.gz
│   │   ├── camelyonpatch_level_2_split_test_x.h5.gz   (0.8 GB)
│   │   └── camelyonpatch_level_2_split_test_y.h5.gz
│   └── extracted_h5/              # Extracted .h5 files (created by Cell 1)
│       ├── train_x.h5, train_y.h5
│       ├── valid_x.h5, valid_y.h5
│       └── test_x.h5, test_y.h5
│
├── saved_results/
│   ├── hybrid_qcnn_*.pth          # Saved model checkpoint
│   ├── results_*.json             # Training metrics
│   └── plots/                     # All generated explainability plots
│
└── pcam/                          # Original PCam package (README, license)
```

---

## Architecture

### Model: `HybridQCNN`

```
Input Image (3×96×96)
        │
        ▼
┌─────────────────────────┐
│   CNN Encoder (32 out)  │  Conv2d→BN→ReLU→MaxPool (×4) → AdaptiveAvgPool → Linear(128→32)
└─────────────────────────┘
        │
        ▼  tanh + nan_to_num + normalize
┌─────────────────────────┐
│   Quantum Layer (5 qb)  │  AmplitudeEmbedding(32 features → 5 qubits) → 2× QCNN Blocks
│   Device: lightning.qubit│  QCNN Block: CNOT pairs → RY/RZ rotations (10 params each)
│   Diff: adjoint         │  Output: ⟨Z₀⟩ (expectation value)
└─────────────────────────┘
        │
        ▼  × learnable scale
    Logit → BCEWithLogitsLoss
```

### Quantum Circuit

```
5 qubits, 2 QCNN blocks, 20 trainable parameters total

AmplitudeEmbedding(32 features, normalize=True)
  ┃
Block 1: CNOT(0,1)→RY(0)→RZ(1) │ CNOT(2,3)→RY(2)→RZ(3) │ CNOT(1,2)→RY(1)→RZ(2) │ CNOT(3,4)→RY(3)→RZ(4)
  ┃
Block 2: Same structure, independent parameters
  ┃
Measurement: ⟨PauliZ(qubit 0)⟩
```

---

## Setup & Installation

### Environment

```bash
# Create and activate environment
python -m venv env1
# Windows:
env1\Scripts\activate

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install pennylane pennylane-lightning
pip install h5py numpy tqdm scikit-learn matplotlib
pip install shap lime captum   # for advanced explainability

# Register as Jupyter kernel (optional)
pip install ipykernel
python -m ipykernel install --user --name=env1 --display-name="Python (env1)"
```

### Dataset

The PCam dataset consists of 96×96px histopathology patches (262,144 train / 32,768 val / 32,768 test). Download the 6 HDF5 files:

```bash
pip install gdown
mkdir -p pcam_h5/raw_gz
cd pcam_h5/raw_gz

gdown 1Ka0XfEMiwgCYPdTI-vv6eUElOBnKFKQ2 -O camelyonpatch_level_2_split_train_x.h5.gz
gdown 1269yhu3pZDP8UYFQs-NYs3FPwuK-nGSG -O camelyonpatch_level_2_split_train_y.h5.gz
gdown 1hgshYGWK8V-eGRy8LToWJJgDU_rXWVJ3 -O camelyonpatch_level_2_split_valid_x.h5.gz
gdown 1bH8ZRbhSVAhScTS0p9-ZzGnX91cHT3uO -O camelyonpatch_level_2_split_valid_y.h5.gz
gdown 1qV65ZqZvWzuIVthK8eVDhIwrbnsJdbg_ -O camelyonpatch_level_2_split_test_x.h5.gz
gdown 17BHrSrwWKjYsOgTMmoqrIjDy6Fa2o_gP -O camelyonpatch_level_2_split_test_y.h5.gz
```

Cell 1 of `running_optimized.ipynb` automatically extracts `.gz → .h5`.

---

## How to Run

### 1. Train the Model

Open `running_optimized.ipynb` → Select `env1` kernel → **Run All Cells**.

Training takes ~6 epochs. Key settings:
- `BATCH_SIZE = 64`, `LR = 5e-5`, `NUM_WORKERS = 4`
- Gradient clipping (`max_norm=1.0`), LR warmup (200 steps) + cosine decay
- NaN-proof forward pass (quantum layer is sensitive to float precision)

### 2. Save Results

After training completes, add a new cell and run the save code (see `save_results.py`).

### 3. Run Explainability

| Notebook | Techniques | Prerequisites |
|----------|-----------|---------------|
| `explainability.ipynb` | Grad-CAM, ROC curve, Confusion matrix, Confidence distribution, Feature analysis | Saved model |
| `explainability_advanced.ipynb` | SHAP, LIME, Integrated Gradients, Saliency maps, Occlusion sensitivity, t-SNE | Saved model + `pip install shap lime captum` |
| `quantum_explainability.ipynb` | Quantum Shapley Values, Gate importance, QuantumEyes (state evolution, Bloch spheres, entanglement entropy, circuit diagram) | Saved model |

---

## Key Files

### `dataset.py`

PyTorch `Dataset` wrapping PCam HDF5 files. Defined as a **separate module** (not inline in the notebook) to enable `num_workers > 0` on Windows for multi-process data loading.

- `PCamH5Dataset(x_h5_path, y_h5_path, transform)` — Lazy-opens HDF5 files with SWMR mode
- `train_transform(x)` — Random horizontal/vertical flips + normalize to [-1, 1]
- `eval_transform(x)` — Normalize to [-1, 1] only

### `running_optimized.ipynb`

Main training notebook with these stability features:
- **No AMP**: Float16 mixed precision is disabled — it causes NaN in PennyLane's `AmplitudeEmbedding`
- **NaN-proof forward pass**: `nan_to_num()` + uniform state fallback for zero-norm vectors
- **NaN gradient detection**: Skips batches with NaN gradients instead of crashing
- **Try-except safety**: Catches PennyLane `ValueError` and skips corrupt batches
- **Gradient clipping**: `max_norm=1.0` prevents weight explosion

### `quantum_explainability.ipynb`

Implements two quantum-native XAI techniques:

**Quantum Shapley Values**: Evaluates all 2⁵=32 qubit coalitions. For each coalition S, runs the circuit with only those qubits' gates active and computes marginal contributions using the Shapley formula: `φᵢ = Σ [|S|!(n-|S|-1)!/n!] × [v(S∪{i}) - v(S)]`

**QuantumEyes**: Captures quantum state vectors at each circuit stage (after embedding, after block 1, after block 2) and visualizes amplitudes, Bloch sphere coordinates (via partial trace), and entanglement entropy (von Neumann entropy of reduced density matrices).

---

## Dependencies

```
torch >= 2.0          # PyTorch with CUDA support
torchvision
pennylane >= 0.35     # Quantum ML framework
pennylane-lightning   # Fast C++ quantum simulator
h5py                  # HDF5 file reading
numpy
tqdm                  # Progress bars
scikit-learn          # Metrics (AUC, accuracy, confusion matrix)
matplotlib            # Plotting
shap                  # SHAP explainability
lime                  # LIME explainability
captum                # Integrated Gradients (PyTorch)
gdown                 # Google Drive downloader (for dataset)
ipykernel             # Jupyter kernel registration
```

---

## Known Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| `ValueError: State vectors have to be of norm 1.0, squared norm nan` | AMP float16 causes NaN in CNN → quantum layer gets NaN input | AMP is disabled; `nan_to_num()` + uniform state fallback added |
| Slow training (~5s/it) | `num_workers=0` in DataLoader (Windows pickle issue) | `dataset.py` is a separate module enabling `num_workers=4` |
| `pip install sklearn` fails | Package renamed | Use `pip install scikit-learn` |
| CUDA not detected | Wrong environment selected | Select `env1` kernel in Jupyter |

---

## Labels

- `0` = Normal tissue (no tumor in center 32×32 region)
- `1` = Tumor tissue (at least one tumor pixel in center 32×32 region)

## License

See `pcam/LICENSE.txt`
