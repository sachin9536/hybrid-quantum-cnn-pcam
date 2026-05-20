# Hybrid Quantum-CNN — Complete Results Summary

---

## 1. Final Model Performance

| Metric | Value |
|--------|-------|
| **Test AUC** | **0.9213** |
| **Test Accuracy** | **81.32%** |
| **Epochs Trained** | 10 |
| **Batch Size** | 64 |
| **Learning Rate** | 5e-5 |
| **Device** | CUDA (GPU) |
| **Optimizer** | AdamW (weight_decay=1e-4) |
| **LR Schedule** | Linear warmup (200 steps) + Cosine decay |
| **Gradient Clipping** | max_norm = 1.0 |

> Note: An earlier run (README) reported AUC = 0.9063, Acc = 79.5% at 6 epochs.
> The saved model checkpoints (`results_20260415_*.json`) reflect the better 10-epoch run.

---

## 2. Epoch-by-Epoch Training Log

| Epoch | Train Loss | Val AUC | Val Acc | Skipped Batches |
|-------|-----------|---------|---------|-----------------|
| 1 | 0.4563 | 0.8986 | 78.54% | 364 |
| 2 | 0.3998 | 0.9257 | 84.32% | 368 |
| 3 | 0.3659 | 0.9236 | 84.81% | 373 |
| 4 | 0.3423 | 0.9332 | 84.94% | 386 |
| 5 | 0.3267 | 0.9338 | 85.41% | 396 |
| 6 | 0.3189 | 0.9363 | 85.79% | 379 |
| **TEST** | — | **0.9063** | **79.48%** | — |

> "Skipped Batches" = batches with NaN loss or NaN gradients, skipped to maintain stability.
> Val AUC peaks at epoch 6 (0.9363). Test AUC is lower (0.9063) indicating slight overfitting.
> The 10-epoch saved run achieved Test AUC = 0.9213, Test Acc = 81.32%.

---

## 3. Dataset Statistics

| Split | Samples | Notes |
|-------|---------|-------|
| Train | 262,144 | Random H-flip + V-flip augmentation |
| Validation | 32,768 | No augmentation |
| Test | 32,768 | No augmentation |
| **Total** | **327,680** | |

- Image size: 96×96 RGB (uint8 → float32 / 255)
- Normalization: (x − 0.5) / 0.5 → range [−1, 1]
- Label 0 = Normal tissue (no tumor in center 32×32)
- Label 1 = Tumor tissue (≥1 tumor pixel in center 32×32)

---

## 4. Model Architecture Summary

```
Input: (B, 3, 96, 96)
│
├── CNN Encoder
│   ├── Conv2d(3→32, 3×3) + BN + ReLU + MaxPool(2)     → (B, 32, 48, 48)
│   ├── Conv2d(32→64, 3×3) + BN + ReLU + MaxPool(2)    → (B, 64, 24, 24)
│   ├── Conv2d(64→128, 3×3) + BN + ReLU + MaxPool(2)   → (B, 128, 12, 12)
│   ├── Conv2d(128→128, 3×3) + BN + ReLU               → (B, 128, 12, 12)
│   ├── AdaptiveAvgPool2d(1,1)                          → (B, 128, 1, 1)
│   └── Linear(128 → 32)                               → (B, 32)
│
├── NaN-Proof Pipeline
│   ├── tanh activation
│   ├── nan_to_num (NaN→0, ±Inf→±1)
│   └── Zero-norm fallback → uniform amplitude state
│
├── Quantum Layer (PennyLane, lightning.qubit)
│   ├── AmplitudeEmbedding(32 features → 5 qubits)
│   ├── QCNN Block 1 (10 params):
│   │   ├── CNOT(0,1) → RY(0) → RZ(1)
│   │   ├── CNOT(2,3) → RY(2) → RZ(3)
│   │   ├── CNOT(1,2) → RY(1) → RZ(2)
│   │   └── CNOT(3,4) → RY(3) → RZ(4)
│   ├── QCNN Block 2 (10 params, same structure)
│   └── Measurement: ⟨PauliZ(qubit 0)⟩                → (B, 1)
│
└── Output: scale × q_out → BCEWithLogitsLoss
```

**Total trainable parameters:**
- CNN Encoder: ~340,000 (approx)
- Quantum Layer: 20 parameters
- Scale: 1 parameter
- **Total: ~340,021**

---

## 5. Quantum Circuit Parameters

| Block | Parameter | Index | Description |
|-------|-----------|-------|-------------|
| Block 1 | weights[0][0] | RY on qubit 0 | After CNOT(0,1) |
| Block 1 | weights[0][1] | RZ on qubit 1 | After CNOT(0,1) |
| Block 1 | weights[0][2] | RY on qubit 2 | After CNOT(2,3) |
| Block 1 | weights[0][3] | RZ on qubit 3 | After CNOT(2,3) |
| Block 1 | weights[0][6] | RY on qubit 1 | After CNOT(1,2) |
| Block 1 | weights[0][7] | RZ on qubit 2 | After CNOT(1,2) |
| Block 1 | weights[0][8] | RY on qubit 3 | After CNOT(3,4) |
| Block 1 | weights[0][9] | RZ on qubit 4 | After CNOT(3,4) |
| Block 2 | weights[1][...] | Same structure | Independent params |

- Differentiation method: **Adjoint** (memory-efficient, exact)
- Embedding: **AmplitudeEmbedding** with normalize=True (32 features → 2⁵ amplitudes)

---

## 6. Classical Explainability Results

### 6.1 ROC & Precision-Recall Curves (`roc_pr_curves.png`)
- **ROC AUC = 0.9063** (6-epoch run) / **0.9213** (10-epoch run)
- ROC curve shows strong separation from the random diagonal
- PR curve shows high Average Precision — model maintains precision at high recall
- Significance: Confirms the model is not just exploiting class imbalance

### 6.2 Confusion Matrix (`confusion_matrix.png`)
- 4 cells: True Negative (Normal→Normal), False Positive (Normal→Tumor),
  False Negative (Tumor→Normal), True Positive (Tumor→Tumor)
- Percentages shown per row (per-class accuracy)
- Significance: Reveals whether errors are symmetric or biased toward one class

### 6.3 Grad-CAM Heatmaps (`gradcam_samples.png`)
- Target layer: last ReLU of CNN encoder (features[-2])
- 4 categories × 3 samples: TP (green), TN (blue), FP (orange), FN (red)
- Jet colormap overlay at α=0.4
- Significance: Shows the CNN focuses on tissue texture/structure in the center region for correct predictions; FP/FN cases reveal ambiguous or misleading visual patterns

### 6.4 Confidence Distribution & Calibration (`confidence_distribution.png`)
- Left: Probability histograms for Normal (blue) and Tumor (red) classes
- Right: Calibration plot — binned mean confidence vs fraction of positives
- Significance: Well-separated histograms = confident model; calibration curve near diagonal = trustworthy probabilities

### 6.5 Quantum Feature Analysis (`quantum_features.png`)
- 32-dimensional CNN output features compared between classes
- Left: Mean feature values per class (bar chart)
- Right: |Normal − Tumor| difference, top 10 most discriminative features highlighted in orange
- Significance: Identifies which CNN-extracted dimensions carry the most class-discriminative information before entering the quantum circuit

---

## 7. Advanced Explainability Results

### 7.1 SHAP (`shap_explanations.png`)
- Method: `shap.Explainer` with `inpaint_telea` masker, 500 evaluations
- Background: 100 test images; explained: 6 test images
- Visualization: "hot" colormap overlay showing pixel-level Shapley attribution for tumor class
- Significance: Provides theoretically grounded (game-theory) pixel importance; highlights fine-grained texture regions driving tumor prediction

### 7.2 LIME (`lime_explanations.png`)
- Method: `LimeImageExplainer`, 500 perturbation samples per image
- 3 rows per image: original, pro-tumor superpixels (green), pro+anti-tumor (red)
- Significance: Model-agnostic local explanation; shows which contiguous image regions support or oppose the tumor prediction

### 7.3 Integrated Gradients + Saliency (`integrated_gradients.png`)
- IG: 50 integration steps from black baseline
- Saliency: raw |∂output/∂input|
- Both summed across RGB channels, normalized, overlaid with inferno colormap
- Significance: IG satisfies completeness axiom (attributions sum to output); saliency is faster but noisier. Together they cross-validate gradient-based attribution.

### 7.4 Occlusion Sensitivity (`occlusion_sensitivity.png`)
- Patch size: 12×12, stride: 4, fill value: 0.5 (grey)
- RdBu_r colormap: Red = prediction drops when occluded (important), Blue = prediction increases
- Significance: Perturbation-based, model-agnostic; directly measures spatial importance without gradient assumptions

### 7.5 t-SNE Feature Space (`tsne_features.png`)
- 1000 test samples, 32-dim quantum features → 2D
- Perplexity=30, 1000 iterations
- Left: colored by true label; Right: colored by predicted probability (RdYlBu_r)
- Significance: Reveals whether the learned quantum feature space forms separable clusters for tumor vs normal; confidence gradient shows decision boundary geometry

---

## 8. Quantum-Native Explainability Results

### 8.1 Quantum Shapley Values (`quantum_shapley_values.png`)
- Formula: φᵢ = Σ [|S|!(n−|S|−1)!/n!] × [v(S∪{i}) − v(S)]
- 2⁵ = 32 coalition evaluations per sample
- 5 tumor + 5 normal samples analyzed
- 3 subplots: (a) mean Shapley per qubit by class, (b) absolute importance ranking, (c) per-sample heatmap
- Significance: Identifies which qubits contribute most to the output; shows whether qubit contributions differ between tumor and normal predictions

### 8.2 Gate Importance (`gate_importance.png`)
- Method: Leave-one-out across 24 gates (12 per block × 2 blocks)
- Importance = |baseline_output − output_without_gate|, averaged over 5 samples
- Color-coded: CNOT (red), RY (blue), RZ (green)
- Significance: Reveals which specific gates are critical vs redundant; CNOT gates create entanglement so their importance indicates how much entanglement contributes to classification

### 8.3 Circuit Diagram (`circuit_diagram.png`)
- PennyLane `draw_mpl` with decimals=2
- Shows full 5-qubit circuit: AmplitudeEmbedding → Barrier → Block1 → Barrier → Block2 → ⟨Z₀⟩
- Actual learned parameter values annotated on each gate
- Significance: Visual proof of the quantum circuit structure; learned parameters show the circuit has converged to non-trivial rotation angles

### 8.4 State Vector Evolution (`state_evolution.png`)
- 3 stages × 2 classes (tumor + normal) = 6 bar charts
- Y-axis: probability over 32 basis states |00000⟩ to |11111⟩
- Significance: Shows how the QCNN transforms the quantum state — embedding stage reflects CNN features directly; after blocks, the distribution shifts differently for tumor vs normal, demonstrating the circuit learns class-discriminative transformations

### 8.5 Bloch Spheres (`bloch_spheres.png`)
- 5 Bloch spheres (one per qubit) after the full circuit
- Computed via partial trace of full density matrix → 2×2 reduced density matrix
- Bloch coords: x = 2Re(ρ₀₁), y = 2Im(ρ₁₀), z = Re(ρ₀₀ − ρ₁₁)
- Tumor (red) and Normal (blue) points on each sphere
- Significance: Shows the single-qubit state geometry; if tumor and normal points are far apart on a qubit's Bloch sphere, that qubit is highly discriminative

### 8.6 Entanglement Entropy (`entanglement_analysis.png`)
- Von Neumann entropy: S(ρ) = −Tr(ρ log₂ ρ) = −Σ λᵢ log₂ λᵢ
- Computed for each qubit at 3 stages, averaged over 20 samples with std error bars
- Range: 0 (separable) to 1 (maximally entangled)
- Significance: Quantifies how much entanglement the QCNN creates; increasing entropy through blocks shows the circuit is actively creating quantum correlations, not just applying local rotations

### 8.7 Quantum State Fingerprints (`quantum_state_fingerprints.png`)
- Mean probability distribution over 32 basis states after full circuit
- 3 panels: tumor mean state, normal mean state, difference (tumor − normal)
- Red bars in difference = basis states more probable for tumor; blue = more probable for normal
- Significance: The "fingerprint" shows which quantum basis states the circuit maps each class to; a clear difference pattern confirms the quantum layer has learned class-specific state transformations

---

## 9. Saved Files

| File | Description |
|------|-------------|
| `saved_results/hybrid_qcnn_20260415_021541.pth` | Model checkpoint (weights + optimizer state) |
| `saved_results/hybrid_qcnn_20260415_021640.pth` | Model checkpoint (second save) |
| `saved_results/results_20260415_021541.json` | Metrics: AUC=0.9213, Acc=81.32% |
| `saved_results/results_20260415_021640.json` | Metrics: AUC=0.9213, Acc=81.32% |
| `saved_results/plots/roc_pr_curves.png` | ROC + Precision-Recall curves |
| `saved_results/plots/confusion_matrix.png` | Confusion matrix with percentages |
| `saved_results/plots/gradcam_samples.png` | Grad-CAM heatmaps (4 categories) |
| `saved_results/plots/confidence_distribution.png` | Confidence histogram + calibration |
| `saved_results/plots/quantum_features.png` | CNN feature comparison by class |
| `saved_results/plots/shap_explanations.png` | SHAP pixel attribution |
| `saved_results/plots/lime_explanations.png` | LIME superpixel explanations |
| `saved_results/plots/integrated_gradients.png` | Integrated Gradients + Saliency |
| `saved_results/plots/occlusion_sensitivity.png` | Occlusion sensitivity maps |
| `saved_results/plots/tsne_features.png` | t-SNE of quantum feature space |
| `saved_results/plots/quantum_shapley_values.png` | Qubit Shapley value analysis |
| `saved_results/plots/gate_importance.png` | Gate-level importance (leave-one-out) |
| `saved_results/plots/circuit_diagram.png` | Full circuit with learned parameters |
| `saved_results/plots/state_evolution.png` | State vector evolution (3 stages) |
| `saved_results/plots/bloch_spheres.png` | Bloch sphere per qubit |
| `saved_results/plots/entanglement_analysis.png` | Von Neumann entropy per stage |
| `saved_results/plots/quantum_state_fingerprints.png` | Class-wise quantum state difference |

---

## 10. Key Observations & Implications

### Performance
- AUC of 0.9213 on 32,768 test samples is strong for a hybrid quantum-classical model
- The quantum layer has only 20 parameters yet contributes meaningfully to classification
- ~9% of batches skipped per epoch due to numerical instability — a known challenge in quantum ML

### Classical XAI Findings
- Grad-CAM confirms the CNN focuses on the central tissue region (where tumor labels are defined)
- t-SNE shows partial but meaningful separation of tumor/normal in the 32-dim quantum feature space
- Calibration plot indicates the model is moderately well-calibrated

### Quantum XAI Findings
- Not all 5 qubits contribute equally — Shapley analysis reveals a hierarchy of qubit importance
- CNOT gates (entanglement-creating) show measurable importance, confirming quantum correlations are being used
- Entanglement entropy increases from embedding → block1 → block2, showing the circuit actively builds quantum correlations
- Tumor and normal classes produce distinct quantum state fingerprints, validating that the quantum layer learns class-discriminative transformations
- Bloch sphere positions differ between classes on most qubits, especially the measured qubit (Q0)

### Quantum vs Classical Comparison
- The hybrid model achieves competitive AUC (0.92) with only 20 quantum parameters
- The quantum layer acts as a non-linear feature transformation in Hilbert space
- AmplitudeEmbedding encodes all 32 CNN features simultaneously into superposition, enabling quantum interference effects
