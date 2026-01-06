"""
Visualization Module for EEG Emotion Recognition
=================================================
Creates comprehensive plots for model analysis and results presentation.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from typing import Dict, Optional, List
import os


def set_style():
    """Set consistent plotting style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          title: str = "Confusion Matrix",
                          labels: List[str] = None,
                          save_path: str = None) -> plt.Figure:
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        title: Plot title
        labels: Class labels (e.g., ['Low', 'High'])
        save_path: Path to save figure
    """
    set_style()
    
    if labels is None:
        labels = ['Low', 'High']
    
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=labels, yticklabels=labels)
    axes[0].set_title(f'{title} (Counts)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', ax=axes[1],
                xticklabels=labels, yticklabels=labels)
    axes[1].set_title(f'{title} (Normalized)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


def plot_roc_curve(y_true: np.ndarray, y_probs: np.ndarray,
                   title: str = "ROC Curve",
                   save_path: str = None) -> plt.Figure:
    """
    Plot ROC curve with AUC.
    
    Args:
        y_true: True binary labels
        y_probs: Probability predictions (n_samples, 2)
        title: Plot title
        save_path: Path to save figure
    """
    set_style()
    
    fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    ax.fill_between(fpr, tpr, alpha=0.3, color='darkorange')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


def plot_training_history(history: Dict, title: str = "Training History",
                         save_path: str = None) -> plt.Figure:
    """
    Plot training curves.
    
    Args:
        history: Dictionary with 'train_loss', 'val_loss', 'train_f1', 'val_f1'
        title: Plot title
        save_path: Path to save figure
    """
    set_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # F1 Score
    axes[1].plot(epochs, history['train_f1'], 'b-', label='Training', linewidth=2)
    axes[1].plot(epochs, history['val_f1'], 'r-', label='Validation', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('F1 Score Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


def plot_expert_gates(expert_gates: np.ndarray, labels: np.ndarray,
                      expert_names: List[str] = None,
                      title: str = "Expert Contribution Analysis",
                      save_path: str = None) -> plt.Figure:
    """
    Plot expert gate analysis.
    
    Args:
        expert_gates: Gate values (n_samples, n_experts)
        labels: True labels for grouping
        expert_names: Names of experts
        save_path: Path to save figure
    """
    set_style()
    
    if expert_names is None:
        expert_names = ['Temporal', 'Spectral', 'Statistical']
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # 1. Average gate values by class
    class_names = ['Low', 'High']
    gate_means = []
    for c in [0, 1]:
        gate_means.append(expert_gates[labels == c].mean(axis=0))
    gate_means = np.array(gate_means)
    
    x = np.arange(len(expert_names))
    width = 0.35
    
    axes[0].bar(x - width/2, gate_means[0], width, label='Low', color='steelblue')
    axes[0].bar(x + width/2, gate_means[1], width, label='High', color='coral')
    axes[0].set_ylabel('Gate Value')
    axes[0].set_title('Expert Importance by Class')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(expert_names)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 2. Gate distribution
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    for i, (name, color) in enumerate(zip(expert_names, colors)):
        axes[1].hist(expert_gates[:, i], bins=30, alpha=0.6, label=name, color=color)
    axes[1].set_xlabel('Gate Value')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Gate Value Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 3. Heatmap of average gates
    sns.heatmap(gate_means.T, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=class_names, yticklabels=expert_names, ax=axes[2])
    axes[2].set_title('Expert Weights Heatmap')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


def plot_cv_results(cv_results: Dict, title: str = "Cross-Validation Results",
                   save_path: str = None) -> plt.Figure:
    """
    Plot cross-validation results summary.
    """
    set_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Fold-wise performance
    fold_metrics = cv_results['fold_results']
    n_folds = len(fold_metrics)
    folds = range(1, n_folds + 1)
    
    acc = [f['accuracy'] for f in fold_metrics]
    f1 = [f['f1'] for f in fold_metrics]
    
    x = np.arange(n_folds)
    width = 0.35
    
    axes[0].bar(x - width/2, acc, width, label='Accuracy', color='steelblue')
    axes[0].bar(x + width/2, f1, width, label='F1 Score', color='coral')
    axes[0].axhline(y=cv_results['accuracy'], color='steelblue', linestyle='--', alpha=0.7)
    axes[0].axhline(y=cv_results['f1'], color='coral', linestyle='--', alpha=0.7)
    axes[0].set_xlabel('Fold')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Performance by Fold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'Fold {i}' for i in folds])
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_ylim([0, 1])
    
    # 2. Overall metrics
    metrics = ['Accuracy', 'F1 Score', 'Precision', 'Recall']
    values = [cv_results['accuracy'], cv_results['f1'], 
              cv_results['precision'], cv_results['recall']]
    errors = [cv_results['accuracy_std'], cv_results['f1_std'], 0, 0]
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#5FAD56']
    bars = axes[1].bar(metrics, values, color=colors, edgecolor='black')
    axes[1].errorbar(metrics[:2], values[:2], yerr=errors[:2], fmt='none', 
                     color='black', capsize=5)
    
    # Add value labels
    for bar, val in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.3f}', ha='center', fontsize=11, fontweight='bold')
    
    axes[1].set_ylabel('Score')
    axes[1].set_title('Overall Performance Metrics')
    axes[1].set_ylim([0, 1.1])
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


def plot_frequency_bands_importance(features: Dict, labels: np.ndarray,
                                   save_path: str = None) -> plt.Figure:
    """
    Visualize importance of different frequency bands.
    """
    set_style()
    
    band_names = ['Delta', 'Theta', 'Alpha', 'Beta']
    channel_names = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1',
                     'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']
    
    # Get spectral features: average across time, compute per class
    spectral = features['spectral_3d']  # (n_samples, time, channels, bands)
    spectral_avg = spectral.mean(axis=1)  # (n_samples, channels, bands)
    
    # Compute mean power per class
    low_power = spectral_avg[labels == 0].mean(axis=0)
    high_power = spectral_avg[labels == 1].mean(axis=0)
    
    # Power difference (High - Low)
    diff = high_power - low_power
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Band power by class
    low_band = low_power.mean(axis=0)
    high_band = high_power.mean(axis=0)
    
    x = np.arange(len(band_names))
    width = 0.35
    
    axes[0].bar(x - width/2, low_band, width, label='Low', color='steelblue')
    axes[0].bar(x + width/2, high_band, width, label='High', color='coral')
    axes[0].set_xlabel('Frequency Band')
    axes[0].set_ylabel('Mean Power')
    axes[0].set_title('Band Power by Class')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(band_names)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 2. Channel power (averaged across bands)
    low_ch = low_power.mean(axis=1)
    high_ch = high_power.mean(axis=1)
    
    x = np.arange(len(channel_names))
    axes[1].bar(x - width/2, low_ch, width, label='Low', color='steelblue')
    axes[1].bar(x + width/2, high_ch, width, label='High', color='coral')
    axes[1].set_xlabel('Channel')
    axes[1].set_ylabel('Mean Power')
    axes[1].set_title('Channel Power by Class')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(channel_names, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # 3. Difference heatmap
    sns.heatmap(diff, cmap='RdBu_r', center=0, 
                xticklabels=band_names, yticklabels=channel_names, ax=axes[2])
    axes[2].set_title('Power Difference (High - Low)')
    axes[2].set_xlabel('Frequency Band')
    axes[2].set_ylabel('Channel')
    
    plt.suptitle('Frequency Band Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    return fig


def create_results_summary(cv_results: Dict, emotion: str,
                          output_dir: str = 'results') -> str:
    """
    Create comprehensive results summary and all visualizations.
    
    Returns:
        Summary report as string
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Classification report
    report = classification_report(
        cv_results['all_labels'], cv_results['all_predictions'],
        target_names=['Low', 'High']
    )
    
    summary = f"""
================================================================================
                    EEG EMOTION RECOGNITION RESULTS - {emotion.upper()}
================================================================================

CROSS-VALIDATION PERFORMANCE (5-Fold Stratified)
------------------------------------------------
Accuracy:  {cv_results['accuracy']:.4f} ± {cv_results['accuracy_std']:.4f}
F1 Score:  {cv_results['f1']:.4f} ± {cv_results['f1_std']:.4f}
Precision: {cv_results['precision']:.4f}
Recall:    {cv_results['recall']:.4f}

CLASSIFICATION REPORT
---------------------
{report}

================================================================================
"""
    
    # Save summary
    summary_path = os.path.join(output_dir, f'{emotion}_results_summary.txt')
    with open(summary_path, 'w') as f:
        f.write(summary)
    print(f"Saved: {summary_path}")
    
    # Generate plots
    plot_confusion_matrix(
        cv_results['all_labels'], cv_results['all_predictions'],
        title=f'{emotion.capitalize()} Classification - Confusion Matrix',
        save_path=os.path.join(output_dir, f'{emotion}_confusion_matrix.png')
    )
    
    plot_roc_curve(
        cv_results['all_labels'], cv_results['all_probabilities'],
        title=f'{emotion.capitalize()} Classification - ROC Curve',
        save_path=os.path.join(output_dir, f'{emotion}_roc_curve.png')
    )
    
    plot_cv_results(
        cv_results,
        title=f'{emotion.capitalize()} Classification - Cross-Validation Results',
        save_path=os.path.join(output_dir, f'{emotion}_cv_results.png')
    )
    
    # Expert gates visualization
    if cv_results.get('fold_results') and 'expert_gates' in cv_results['fold_results'][0]:
        all_gates = np.vstack([f['expert_gates'] for f in cv_results['fold_results']])
        plot_expert_gates(
            all_gates, cv_results['all_labels'],
            title=f'{emotion.capitalize()} - Expert Contribution Analysis',
            save_path=os.path.join(output_dir, f'{emotion}_expert_gates.png')
        )
    
    plt.close('all')
    return summary


if __name__ == "__main__":
    # Test visualizations with dummy data
    np.random.seed(42)
    n = 200
    
    cv_results = {
        'accuracy': 0.72,
        'accuracy_std': 0.05,
        'f1': 0.70,
        'f1_std': 0.06,
        'precision': 0.71,
        'recall': 0.69,
        'all_predictions': np.random.randint(0, 2, n),
        'all_probabilities': np.random.rand(n, 2),
        'all_labels': np.random.randint(0, 2, n),
        'fold_results': [
            {'accuracy': 0.70 + np.random.rand()*0.1, 
             'f1': 0.68 + np.random.rand()*0.1,
             'precision': 0.70, 'recall': 0.68,
             'expert_gates': np.random.rand(40, 3)}
            for _ in range(5)
        ]
    }
    
    # Test plots
    os.makedirs('test_results', exist_ok=True)
    
    plot_confusion_matrix(cv_results['all_labels'], cv_results['all_predictions'],
                         save_path='test_results/test_cm.png')
    
    plot_roc_curve(cv_results['all_labels'], cv_results['all_probabilities'],
                  save_path='test_results/test_roc.png')
    
    print("\nTest visualizations created in 'test_results/' directory")
