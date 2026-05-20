# What to Share — Hybrid Quantum-CNN Project

Your project is ~15GB because of the PCam dataset. **You only need ~8MB** to share your work.

---

## ❌ EXCLUDE These (14.5 GB of dataset files)

| Folder | Why exclude |
|--------|------------|
| `pcam_h5/raw_gz/` | ~8 GB of downloaded `.h5.gz` files |
| `pcam_h5/extracted_h5/` | ~7 GB of extracted `.h5` files |
| `__pycache__/` | Python cache, auto-generated |
| `.git/` | Git history, not needed for sharing |
| `pcam/.git/` | Nested git history |

---

## ✅ INCLUDE These Files (~8 MB total)

### Core Code
| File | Size | What it does |
|------|------|-------------|
| `running_optimized.ipynb` | 23 KB | **Main training notebook** — trains the Hybrid Quantum-CNN model on PCam (96×96 histopathology patches). Uses CNN encoder → 5-qubit quantum circuit → binary classification. Includes NaN-proof pipeline, gradient clipping, LR warmup+cosine decay. |
| `dataset.py` | 3 KB | **Dataset loader** — PyTorch Dataset class that reads PCam HDF5 files. Defined as a separate module to enable multi-process data loading on Windows. |
| `save_results.py` | 1 KB | **Save script** — saves trained model weights (`.pth`) and test metrics (`.json`). |

### Explainability Notebooks
| File | Size | What it does |
|------|------|-------------|
| `explainability.ipynb` | 29 KB | **Classical XAI** — Grad-CAM heatmaps, ROC curve, Precision-Recall curve, Confusion matrix, Prediction confidence distribution, Calibration plot, Quantum feature analysis (mean features per class). |
| `explainability_advanced.ipynb` | 32 KB | **Advanced XAI** — SHAP (Shapley pixel attribution), LIME (superpixel explanations), Integrated Gradients, Saliency maps, Occlusion sensitivity, t-SNE visualization of quantum feature space. |
| `quantum_explainability.ipynb` | 48 KB | **Quantum-native XAI** — Quantum Shapley Values (qubit & gate-level contribution via game theory over 2⁵ coalitions), QuantumEyes (state vector evolution, Bloch sphere visualization, entanglement entropy, circuit diagram with learned params, quantum state fingerprints). |

### Results & Outputs
| File/Folder | Size | What it contains |
|-------------|------|-----------------|
| `saved_results/hybrid_qcnn_*.pth` | 3 MB | Trained model weights (can reload and run inference) |
| `saved_results/results_*.json` | < 1 KB | Test metrics: **AUC = 0.906, Accuracy = 79.5%** |
| `saved_results/plots/` | ~4 MB | All 16 generated explainability plots (see below) |

### Documentation
| File | Size | What it does |
|------|------|-------------|
| `README.md` | 9 KB | Full project documentation — architecture, setup, how to run, dependencies, known issues |
| `verify_setup.py` | 3 KB | Environment verification script — checks CUDA, PennyLane, all dependencies |

---

## Generated Plots (in `saved_results/plots/`)

| Plot | Technique | Shows |
|------|-----------|-------|
| `roc_pr_curves.png` | ROC + PR | Classification performance (AUC = 0.906) |
| `confusion_matrix.png` | Confusion Matrix | TP/TN/FP/FN breakdown |
| `gradcam_samples.png` | Grad-CAM | Where the CNN focuses for each prediction |
| `confidence_distribution.png` | Histogram + Calibration | Model confidence for tumor vs normal |
| `quantum_features.png` | Feature Analysis | Which quantum input features differ by class |
| `shap_explanations.png` | SHAP | Pixel-level Shapley attribution |
| `lime_explanations.png` | LIME | Superpixel regions for/against tumor |
| `integrated_gradients.png` | IntGrad + Saliency | Gradient-based pixel attribution |
| `occlusion_sensitivity.png` | Occlusion | Critical image regions (sliding patch) |
| `quantum_shapley_values.png` | Quantum Shapley | Each qubit's contribution to the output |
| `gate_importance.png` | Gate-level Analysis | Which quantum gates matter most (CNOT/RY/RZ) |
| `circuit_diagram.png` | Circuit Viz | Full quantum circuit with learned parameter values |
| `state_evolution.png` | QuantumEyes | State amplitudes after embedding → block1 → block2 |
| `bloch_spheres.png` | Bloch Spheres | 3D qubit states: tumor vs normal |
| `entanglement_analysis.png` | Entanglement | Von Neumann entropy per qubit per layer |
| `quantum_state_fingerprints.png` | State Fingerprints | Probability distribution difference between classes |

---

## Quick Zip Command (PowerShell)

```powershell
cd C:\Users\sachi\Desktop
Compress-Archive -Path @(
    "Major_Proejct\running_optimized.ipynb",
    "Major_Proejct\dataset.py",
    "Major_Proejct\save_results.py",
    "Major_Proejct\explainability.ipynb",
    "Major_Proejct\explainability_advanced.ipynb",
    "Major_Proejct\quantum_explainability.ipynb",
    "Major_Proejct\saved_results",
    "Major_Proejct\README.md",
    "Major_Proejct\SHARING_GUIDE.md",
    "Major_Proejct\verify_setup.py"
) -DestinationPath "QCNN_Project.zip" -Force
```

This gives you a **~8 MB zip** with everything needed to demonstrate your project.
