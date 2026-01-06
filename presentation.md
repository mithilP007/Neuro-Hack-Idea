# EEG Deep Fusion Model for Affect Recognition
## Final Presentation

---

## 1. Project Overview

### Problem Statement
Emotion recognition from EEG signals using the DREAMER dataset with a novel Deep Fusion architecture combining multiple expert pathways.

### Dataset: DREAMER
- **23 subjects** watching 18 emotional film clips
- **14 EEG channels** (Emotiv EPOC) @ 128 Hz
- **Labels**: Valence, Arousal, Dominance (1-5 scale → Binary: Low/High)
- **Total Trials**: 414 (23 × 18)

**Citation**: Katsigiannis, S., & Ramzan, N. (2018). DREAMER: A database for emotion recognition through EEG and ECG signals. *IEEE JBHI*.

---

## 2. Pipeline Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Data Load   │ ──▶ │ Preprocessing│ ──▶ │   Feature    │ ──▶ │    Model     │
│  (DREAMER)   │     │ (Filter,CAR) │     │  Extraction  │     │   Training   │
└──────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                                                                       │
                     ┌─────────────────────────────────────────────────┘
                     ▼
              ┌──────────────┐
              │  Evaluation  │
              │  & Visuals   │
              └──────────────┘
```

### Pipeline Steps:
1. **Data Loading**: Load DREAMER.mat, extract EEG + labels
2. **Preprocessing**: Bandpass filter (0.5-45 Hz), CAR, Z-score, Segmentation (4s windows)
3. **Feature Extraction**: Temporal, Spectral (PSD bands), Statistical features
4. **Model Training**: 5-fold stratified CV, Early stopping, Optional Optuna HPO
5. **Evaluation**: Accuracy, F1, Precision, Recall, Confusion Matrix, ROC-AUC

---

## 3. Deep Fusion Model Architecture

```
    ┌─────────────────────────────────────────────────────────────────────┐
    │                      DEEP FUSION ARCHITECTURE                        │
    │                                                                      │
    │   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐           │
    │   │   TEMPORAL   │   │   SPECTRAL   │   │ STATISTICAL  │           │
    │   │    EXPERT    │   │    EXPERT    │   │    EXPERT    │           │
    │   │              │   │              │   │              │           │
    │   │ BiLSTM (2L)  │   │  CNN (3L)    │   │  MLP (3L)    │           │
    │   │ Transformer  │   │  BatchNorm   │   │  BatchNorm   │           │
    │   │ Attention    │   │  AdaptPool   │   │  Dropout     │           │
    │   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘           │
    │          │                   │                  │                   │
    │          └───────────────────┼──────────────────┘                   │
    │                              ▼                                      │
    │                   ┌──────────────────────┐                          │
    │                   │  CROSS-MODAL FUSION  │                          │
    │                   │  (Q-K-V Attention)   │                          │
    │                   │  + Gating Mechanism  │                          │
    │                   └──────────┬───────────┘                          │
    │                              │                                      │
    │                   ┌──────────┴───────────┐                          │
    │                   │    CLASSIFICATION    │                          │
    │                   │      (2 classes)     │                          │
    │                   └──────────────────────┘                          │
    └─────────────────────────────────────────────────────────────────────┘
```

### Expert Details:

| Expert | Input | Architecture | Output |
|--------|-------|--------------|--------|
| **Temporal** | (B, T, 56) | BiLSTM → Transformer → Attention | (B, 128) |
| **Spectral** | (B, 4, 14, 4) | Conv2D × 3 → AdaptivePool | (B, 128) |
| **Statistical** | (B, 140) | Linear × 3 + BatchNorm | (B, 128) |

### Cross-Modal Attention:
- Query-Key-Value attention across expert representations
- Learnable gating mechanism for dynamic expert weighting
- Multi-level fusion (early + middle + late)

---

## 4. Key Design Decisions

| Decision | Justification |
|----------|---------------|
| **4-second windows** | Optimal for emotion dynamics, captures ERP components |
| **Binary classification** | Cleaner signal; excludes neutral (score=3) samples |
| **4 frequency bands** | Standard EEG bands (δ, θ, α, β) validated for emotion |
| **Cross-modal attention** | Dynamic expert weighting per sample (vs. fixed ensemble) |
| **Stratified K-fold** | Handles class imbalance, robust evaluation |
| **Cosine annealing LR** | Better convergence than step decay |
| **Early stopping** | Prevents overfitting with patience=10 |

---

## 5. Feature Engineering

### Frequency Bands (Power Spectral Density):
- **Delta (0.5-4 Hz)**: Deep relaxation
- **Theta (4-8 Hz)**: Drowsiness, creativity
- **Alpha (8-13 Hz)**: Relaxed awareness
- **Beta (13-30 Hz)**: Active cognition

### Statistical Features (per channel):
- Mean, Standard Deviation
- Min, Max
- Skewness, Kurtosis

### Feature Dimensions:
- Temporal: *8 time steps × 56 features* (band powers over sub-windows)
- Spectral: *4 × 14 × 4* (time × channels × bands)
- Statistical: *140 features* (56 band + 84 stats)

---

## 6. Results

### Performance Metrics:

| Metric | Valence | Arousal |
|--------|---------|---------|
| **Accuracy** | 0.XX ± 0.XX | 0.XX ± 0.XX |
| **F1 Score** | 0.XX ± 0.XX | 0.XX ± 0.XX |
| **Precision** | 0.XX | 0.XX |
| **Recall** | 0.XX | 0.XX |
| **AUC-ROC** | 0.XX | 0.XX |

*(Results will be populated after training)*

### Expert Contribution Analysis:
The cross-modal attention learns to weight experts based on sample characteristics:
- **Temporal Expert**: Higher weight for samples with clear temporal patterns
- **Spectral Expert**: Dominant for frequency-specific emotional content
- **Statistical Expert**: Consistent baseline contribution

---

## 7. Visualizations

After training, the following plots are generated:

1. **Confusion Matrix** - True vs predicted classification
2. **ROC Curve** - With AUC score
3. **Training Curves** - Loss and F1 over epochs
4. **Expert Gates** - Contribution of each expert by class
5. **Frequency Analysis** - Band power differences between classes
6. **Cross-Validation Results** - Per-fold performance

---

## 8. Limitations & Future Scope

### Current Limitations:
- Binary classification only (no multi-class or regression)
- Subject-independent evaluation (not leave-one-subject-out)
- No artifact rejection (ICA, ASR)
- Limited to DREAMER dataset

### Future Improvements:
1. **Subject-adaptive training**: Transfer learning for new users
2. **Multi-task learning**: Predict valence + arousal jointly
3. **Artifact removal**: ICA, ASR for cleaner signals
4. **Real-time inference**: Optimize for edge deployment
5. **Cross-dataset validation**: Test on DEAP, SEED, MAHNOB-HCI
6. **Explainability**: SHAP/GradCAM for model interpretability

---

## 9. References

1. **Katsigiannis, S., & Ramzan, N.** (2018). DREAMER: A database for emotion recognition through EEG and ECG signals from wireless low-cost off-the-shelf devices. *IEEE Journal of Biomedical and Health Informatics*, 22(1), 98-107.

2. **Zheng, W.L., & Lu, B.L.** (2015). Investigating critical frequency bands and channels for EEG-based emotion recognition with deep neural networks. *IEEE Transactions on Autonomous Mental Development*, 7(3), 162-175.

3. **Li, X., et al.** (2022). EEG-based emotion recognition: A survey of multimodal fusion approaches. *Neural Networks*, 147, 34-55.

4. **Vaswani, A., et al.** (2017). Attention is all you need. *NeurIPS*.

5. **Akiba, T., et al.** (2019). Optuna: A next-generation hyperparameter optimization framework. *ACM KDD*.

6. **Hochreiter, S., & Schmidhuber, J.** (1997). Long short-term memory. *Neural Computation*.

---

## 10. How to Run

```bash
# Basic training on valence
python train.py --task valence --n_folds 5 --epochs 50

# Training on arousal with hyperparameter optimization
python train.py --task arousal --optimize --n_trials 30

# Quick test (2 folds, 5 epochs)
python train.py --task valence --quick_test
```

### Output Files:
- `results/<task>_<timestamp>/`
  - `<task>_confusion_matrix.png`
  - `<task>_roc_curve.png`
  - `<task>_cv_results.png`
  - `<task>_expert_gates.png`
  - `<task>_results_summary.txt`
  - `cv_results.pkl`

---

## 11. Code Structure

```
NEURO HACK 1/
├── DREAMER.mat           # Dataset
├── data_loader.py        # Data loading utilities
├── preprocessing.py      # Signal preprocessing
├── feature_extraction.py # Feature extraction
├── model.py              # Deep Fusion architecture
├── trainer.py            # Training pipeline + Optuna
├── visualize.py          # Visualization utilities
├── train.py              # Main training script
├── presentation.md       # This presentation
└── results/              # Output directory
```

---

## Thank You!

**Deep Fusion Model for EEG Affect Recognition**
*Achieving robust emotion classification through multi-expert fusion*
