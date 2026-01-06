"""
ALTERNATIVE TRAINING SCRIPT (XGBoost + Sklearn)
================================================
This script works without PyTorch dependency.
Uses the same preprocessing and feature extraction pipeline,
but replaces the Deep Fusion model with XGBoost for classification.

This can be used:
1. As a baseline comparison for the Deep Fusion model
2. When PyTorch is unavailable or has issues
3. For quick prototyping and feature validation

Usage:
    python train_xgboost.py --task valence
"""

import numpy as np
import os
import sys
import time
import pickle
from datetime import datetime
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                             recall_score, classification_report, confusion_matrix,
                             roc_curve, auc)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

# Local imports
from data_loader import DREAMERLoader
from preprocessing import preprocess_dataset
from feature_extraction import extract_features_dataset


def print_banner():
    banner = """
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                                                                      ║
    ║               EEG EMOTION RECOGNITION - XGBOOST BASELINE             ║
    ║                                                                      ║
    ║          Fast, Reliable Alternative to Deep Fusion Model             ║
    ║                                                                      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def create_feature_matrix(features):
    """Combine all features into a single feature matrix."""
    # Flatten temporal features: (n_samples, time_steps, features) -> (n_samples, time_steps * features)
    temporal_flat = features['temporal'].reshape(features['temporal'].shape[0], -1)
    
    # Flatten spectral features: (n_samples, time, channels, bands) -> (n_samples, time*channels*bands)
    spectral_flat = features['spectral_3d'].reshape(features['spectral_3d'].shape[0], -1)
    
    # Statistical features are already flat
    statistical = features['statistical']
    
    # Combine all
    X = np.hstack([temporal_flat, spectral_flat, statistical])
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"  Temporal:    {temporal_flat.shape[1]} features")
    print(f"  Spectral:    {spectral_flat.shape[1]} features")
    print(f"  Statistical: {statistical.shape[1]} features")
    
    return X


def plot_results(y_true, y_pred, y_probs, output_dir, emotion):
    """Generate all result plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
    axes[0].set_title(f'{emotion.capitalize()} - Confusion Matrix (Counts)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues', ax=axes[1],
                xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
    axes[1].set_title(f'{emotion.capitalize()} - Confusion Matrix (Normalized)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{emotion}_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {emotion}_confusion_matrix.png")
    
    # 2. ROC Curve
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
    plt.savefig(os.path.join(output_dir, f'{emotion}_roc_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {emotion}_roc_curve.png")
    
    # 3. Metrics Bar Chart
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'F1 Score': f1_score(y_true, y_pred, average='weighted'),
        'Precision': precision_score(y_true, y_pred, average='weighted'),
        'Recall': recall_score(y_true, y_pred, average='weighted'),
        'AUC-ROC': roc_auc
    }
    
    plt.figure(figsize=(10, 6))
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#5FAD56', '#9B59B6']
    bars = plt.bar(list(metrics.keys()), list(metrics.values()), color=colors, edgecolor='black')
    
    for bar, val in zip(bars, metrics.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')
    
    plt.ylabel('Score')
    plt.title(f'{emotion.capitalize()} Classification - Performance Metrics')
    plt.ylim([0, 1.15])
    plt.grid(True, alpha=0.3, axis='y')
    plt.savefig(os.path.join(output_dir, f'{emotion}_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {emotion}_metrics.png")
    
    return metrics, roc_auc


def train_xgboost_cv(X, y, n_folds=5):
    """Train XGBoost with cross-validation."""
    print(f"\n{'='*60}")
    print(f"Training XGBoost Ensemble ({n_folds}-Fold CV)")
    print(f"{'='*60}")
    
    # Create XGBoost pipeline
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('xgb', xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            use_label_encoder=False,
            eval_metric='logloss'
        ))
    ])
    
    # Cross-validation
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    all_preds = np.zeros(len(y))
    all_probs = np.zeros((len(y), 2))
    fold_metrics = []
    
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


def train_ensemble_cv(X, y, n_folds=5):
    """Train ensemble of multiple models."""
    print(f"\n{'='*60}")
    print(f"Training Ensemble Model ({n_folds}-Fold CV)")
    print(f"{'='*60}")
    
    # Create ensemble
    xgb_clf = xgb.XGBClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.1,
        random_state=42, n_jobs=-1, use_label_encoder=False, eval_metric='logloss'
    )
    
    rf_clf = RandomForestClassifier(
        n_estimators=150, max_depth=10, random_state=42, n_jobs=-1
    )
    
    gb_clf = GradientBoostingClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
    )
    
    svm_clf = SVC(kernel='rbf', probability=True, random_state=42)
    
    ensemble = VotingClassifier(
        estimators=[
            ('xgb', xgb_clf),
            ('rf', rf_clf),
            ('gb', gb_clf),
            ('svm', svm_clf)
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
    parser.add_argument('--model', default='xgboost', choices=['xgboost', 'ensemble'])
    parser.add_argument('--output_dir', default='results')
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'{args.task}_xgb_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n📁 Output: {output_dir}")
    print(f"🎯 Task: {args.task.upper()}")
    print(f"🔄 Folds: {args.n_folds}")
    print(f"🤖 Model: {args.model}")
    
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
    
    # Create feature matrix
    X = create_feature_matrix(features)
    y = features['labels']
    
    print(f"\nClass distribution: Low={sum(y==0)}, High={sum(y==1)}")
    
    # STEP 4: Training
    print("\n" + "="*60)
    print("STEP 4: MODEL TRAINING")
    print("="*60)
    
    if args.model == 'xgboost':
        all_preds, all_probs, fold_metrics, model = train_xgboost_cv(X, y, args.n_folds)
    else:
        all_preds, all_probs, fold_metrics, model = train_ensemble_cv(X, y, args.n_folds)
    
    # STEP 5: Results
    print("\n" + "="*60)
    print("STEP 5: RESULTS")
    print("="*60)
    
    metrics, roc_auc = plot_results(y, all_preds.astype(int), all_probs, output_dir, args.task)
    
    # Calculate aggregate metrics
    acc_mean = np.mean([f['accuracy'] for f in fold_metrics])
    acc_std = np.std([f['accuracy'] for f in fold_metrics])
    f1_mean = np.mean([f['f1'] for f in fold_metrics])
    f1_std = np.std([f['f1'] for f in fold_metrics])
    
    # Classification report
    report = classification_report(y, all_preds.astype(int), target_names=['Low', 'High'])
    
    # Save summary
    summary = f"""
================================================================================
                    EEG EMOTION RECOGNITION RESULTS - {args.task.upper()}
                    Model: {args.model.upper()}
================================================================================

CROSS-VALIDATION PERFORMANCE ({args.n_folds}-Fold Stratified)
------------------------------------------------
Accuracy:  {acc_mean:.4f} ± {acc_std:.4f}
F1 Score:  {f1_mean:.4f} ± {f1_std:.4f}
Precision: {metrics['Precision']:.4f}
Recall:    {metrics['Recall']:.4f}
AUC-ROC:   {roc_auc:.4f}

CLASSIFICATION REPORT
---------------------
{report}

FOLD-WISE RESULTS
-----------------
"""
    for i, fm in enumerate(fold_metrics):
        summary += f"Fold {i+1}: Accuracy={fm['accuracy']:.4f}, F1={fm['f1']:.4f}\n"
    
    summary += f"""
================================================================================
"""
    
    summary_path = os.path.join(output_dir, f'{args.task}_results_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(summary)
    
    print(summary)
    
    # Save model
    model_path = os.path.join(output_dir, f'{args.task}_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved model: {model_path}")
    
    # Final summary
    elapsed = time.time() - start_time
    
    print(f"\n{'='*60}")
    print("🎉 TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"⏱️  Total time: {elapsed:.1f} seconds")
    print(f"📊 Final Results:")
    print(f"   • Accuracy:  {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"   • F1 Score:  {f1_mean:.4f} ± {f1_std:.4f}")
    print(f"   • AUC-ROC:   {roc_auc:.4f}")
    print(f"📁 Results saved to: {output_dir}")
    
    return {
        'accuracy': acc_mean,
        'accuracy_std': acc_std,
        'f1': f1_mean,
        'f1_std': f1_std,
        'auc': roc_auc
    }


if __name__ == "__main__":
    results = main()
