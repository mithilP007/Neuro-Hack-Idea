"""
SKLEARN-ONLY TRAINING SCRIPT FOR EEG EMOTION RECOGNITION
=========================================================
Uses only sklearn classifiers (no XGBoost/PyTorch dependencies).
This demonstrates the complete pipeline works correctly.

Usage:
    python train_sklearn.py --task valence --n_folds 5
"""

import numpy as np
import os
import sys
import time
import pickle
from datetime import datetime
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                             recall_score, classification_report, confusion_matrix,
                             roc_curve, auc)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import argparse

# Local imports
from data_loader import DREAMERLoader
from preprocessing import preprocess_dataset
from feature_extraction import extract_features_dataset


def print_banner():
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                                                                      ║
    ║               EEG EMOTION RECOGNITION - SKLEARN VERSION              ║
    ║                                                                      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)


def create_feature_matrix(features):
    """Combine all features into a single feature matrix."""
    temporal_flat = features['temporal'].reshape(features['temporal'].shape[0], -1)
    spectral_flat = features['spectral_3d'].reshape(features['spectral_3d'].shape[0], -1)
    statistical = features['statistical']
    
    X = np.hstack([temporal_flat, spectral_flat, statistical])
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"  Temporal:    {temporal_flat.shape[1]} features")
    print(f"  Spectral:    {spectral_flat.shape[1]} features")
    print(f"  Statistical: {statistical.shape[1]} features")
    
    return X


def plot_confusion_matrix(y_true, y_pred, output_dir, emotion):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Counts
    im1 = axes[0].imshow(cm, cmap='Blues')
    axes[0].set_title(f'{emotion.capitalize()} - Confusion Matrix (Counts)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(['Low', 'High'])
    axes[0].set_yticklabels(['Low', 'High'])
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=14)
    
    # Normalized
    im2 = axes[1].imshow(cm_norm, cmap='Blues')
    axes[1].set_title(f'{emotion.capitalize()} - Confusion Matrix (Normalized)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(['Low', 'High'])
    axes[1].set_yticklabels(['Low', 'High'])
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f'{cm_norm[i, j]:.2%}', ha='center', va='center', fontsize=14)
    
    plt.tight_layout()
    path = os.path.join(output_dir, f'{emotion}_confusion_matrix.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_roc_curve(y_true, y_probs, output_dir, emotion):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.fill_between(fpr, tpr, alpha=0.3, color='darkorange')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{emotion.capitalize()} - ROC Curve')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    
    path = os.path.join(output_dir, f'{emotion}_roc_curve.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")
    
    return roc_auc


def plot_metrics(metrics, output_dir, emotion):
    """Plot and save metrics bar chart."""
    plt.figure(figsize=(10, 6))
    names = list(metrics.keys())
    values = list(metrics.values())
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#5FAD56', '#9B59B6']
    
    bars = plt.bar(names, values, color=colors[:len(names)], edgecolor='black')
    
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')
    
    plt.ylabel('Score')
    plt.title(f'{emotion.capitalize()} Classification - Performance Metrics')
    plt.ylim([0, 1.15])
    plt.grid(True, alpha=0.3, axis='y')
    
    path = os.path.join(output_dir, f'{emotion}_metrics.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_cv_results(fold_metrics, output_dir, emotion):
    """Plot cross-validation results per fold."""
    n_folds = len(fold_metrics)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(n_folds)
    width = 0.35
    
    acc = [f['accuracy'] for f in fold_metrics]
    f1 = [f['f1'] for f in fold_metrics]
    
    ax.bar(x - width/2, acc, width, label='Accuracy', color='steelblue')
    ax.bar(x + width/2, f1, width, label='F1 Score', color='coral')
    ax.axhline(y=np.mean(acc), color='steelblue', linestyle='--', alpha=0.7, label=f'Mean Acc: {np.mean(acc):.3f}')
    ax.axhline(y=np.mean(f1), color='coral', linestyle='--', alpha=0.7, label=f'Mean F1: {np.mean(f1):.3f}')
    
    ax.set_xlabel('Fold')
    ax.set_ylabel('Score')
    ax.set_title(f'{emotion.capitalize()} - Cross-Validation Results')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Fold {i+1}' for i in range(n_folds)])
    ax.legend()
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3, axis='y')
    
    path = os.path.join(output_dir, f'{emotion}_cv_results.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def train_ensemble_cv(X, y, n_folds=5):
    """Train ensemble with cross-validation."""
    print(f"\n{'='*60}")
    print(f"Training Sklearn Ensemble ({n_folds}-Fold CV)")
    print(f"{'='*60}")
    
    # Create a robust ensemble
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
    svm = SVC(kernel='rbf', probability=True, random_state=42)
    lr = LogisticRegression(max_iter=500, random_state=42)
    
    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf),
            ('gb', gb),
            ('mlp', mlp),
            ('svm', svm),
            ('lr', lr)
        ],
        voting='soft',
        n_jobs=-1
    )
    
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('ensemble', ensemble)
    ])
    
    # Cross-validation
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    all_preds = np.zeros(len(y))
    all_probs = np.zeros((len(y), 2))
    fold_metrics = []
    
    with joblib.parallel_backend('threading'):
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\nFold {fold+1}/{n_folds}")
            print("-" * 40)
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            model.fit(X_train, y_train)
            
            preds = model.predict(X_val)
            probs = model.predict_proba(X_val)
            
            all_preds[val_idx] = preds
            all_probs[val_idx] = probs
            
            fold_acc = accuracy_score(y_val, preds)
            fold_f1 = f1_score(y_val, preds, average='weighted')
            
            fold_metrics.append({
                'accuracy': fold_acc,
                'f1': fold_f1,
                'precision': precision_score(y_val, preds, average='weighted'),
                'recall': recall_score(y_val, preds, average='weighted')
            })
            
            print(f"  Accuracy: {fold_acc:.4f} | F1: {fold_f1:.4f}")
    
    return all_preds, all_probs, fold_metrics, model


def main():
    print_banner()
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', default='DREAMER.mat')
    parser.add_argument('--task', default='valence', choices=['valence', 'arousal', 'dominance'])
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--output_dir', default='results')
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'{args.task}_sklearn_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n📁 Output: {output_dir}")
    print(f"🎯 Task: {args.task.upper()}")
    print(f"🔄 Folds: {args.n_folds}")
    
    start_time = time.time()
    
    # STEP 1: Data Loading
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING")
    print("="*60)
    
    loader = DREAMERLoader(args.data_path)
    eeg_data, labels, subjects = loader.extract_all_data(emotion=args.task)
    
    # STEP 2: Preprocessing
    print("\n" + "="*60)
    print("STEP 2: PREPROCESSING")
    print("="*60)
    
    segments, seg_labels, seg_subjects = preprocess_dataset(
        eeg_data, labels, subjects,
        window_sec=4.0, overlap_sec=2.0
    )
    
    # STEP 3: Feature Extraction
    print("\n" + "="*60)
    print("STEP 3: FEATURE EXTRACTION")
    print("="*60)
    
    features = extract_features_dataset(segments, seg_labels, seg_subjects)
    
    X = create_feature_matrix(features)
    y = features['labels']
    
    print(f"\nClass distribution: Low={sum(y==0)}, High={sum(y==1)}")
    
    # STEP 4: Training
    print("\n" + "="*60)
    print("STEP 4: MODEL TRAINING")
    print("="*60)
    
    all_preds, all_probs, fold_metrics, model = train_ensemble_cv(X, y, args.n_folds)
    
    # STEP 5: Results & Visualization
    print("\n" + "="*60)
    print("STEP 5: RESULTS & VISUALIZATION")
    print("="*60)
    
    # Generate all plots
    plot_confusion_matrix(y, all_preds.astype(int), output_dir, args.task)
    roc_auc = plot_roc_curve(y, all_probs, output_dir, args.task)
    plot_cv_results(fold_metrics, output_dir, args.task)
    
    # Calculate metrics
    acc_mean = np.mean([f['accuracy'] for f in fold_metrics])
    acc_std = np.std([f['accuracy'] for f in fold_metrics])
    f1_mean = np.mean([f['f1'] for f in fold_metrics])
    f1_std = np.std([f['f1'] for f in fold_metrics])
    prec_mean = np.mean([f['precision'] for f in fold_metrics])
    rec_mean = np.mean([f['recall'] for f in fold_metrics])
    
    metrics = {
        'Accuracy': acc_mean,
        'F1 Score': f1_mean,
        'Precision': prec_mean,
        'Recall': rec_mean,
        'AUC-ROC': roc_auc
    }
    plot_metrics(metrics, output_dir, args.task)
    
    # Classification report
    report = classification_report(y, all_preds.astype(int), target_names=['Low', 'High'])
    
    # Summary
    summary = f"""
================================================================================
              EEG EMOTION RECOGNITION RESULTS - {args.task.upper()}
              Model: SKLEARN ENSEMBLE (RF + GB + MLP + SVM + LR)
================================================================================

CROSS-VALIDATION PERFORMANCE ({args.n_folds}-Fold Stratified)
------------------------------------------------
Accuracy:  {acc_mean:.4f} ± {acc_std:.4f}
F1 Score:  {f1_mean:.4f} ± {f1_std:.4f}
Precision: {prec_mean:.4f}
Recall:    {rec_mean:.4f}
AUC-ROC:   {roc_auc:.4f}

CLASSIFICATION REPORT
---------------------
{report}

FOLD-WISE RESULTS
-----------------
"""
    for i, fm in enumerate(fold_metrics):
        summary += f"Fold {i+1}: Acc={fm['accuracy']:.4f}, F1={fm['f1']:.4f}, Prec={fm['precision']:.4f}, Rec={fm['recall']:.4f}\n"
    
    summary += f"""
================================================================================
Training completed in {time.time()-start_time:.1f} seconds
================================================================================
"""
    
    # Save summary
    summary_path = os.path.join(output_dir, f'{args.task}_results_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(summary)
    print(f"Saved: {summary_path}")
    
    # Save model
    model_path = os.path.join(output_dir, f'{args.task}_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved: {model_path}")
    
    # Print final results
    print(summary)
    
    print(f"\n🎉 TRAINING COMPLETE!")
    print(f"📁 All results saved to: {output_dir}")
    
    return metrics


if __name__ == "__main__":
    results = main()
