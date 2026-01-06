"""
MAIN TRAINING SCRIPT FOR EEG DEEP FUSION MODEL
===============================================
Complete pipeline: Data Loading → Preprocessing → Feature Extraction → Training → Evaluation

Usage:
    python train.py --task valence --n_folds 5 --epochs 50
    python train.py --task arousal --optimize --n_trials 20
    
Author: EEG Affect Recognition System
"""

import argparse
import os
import sys
import time
import numpy as np
import torch
import pickle
from datetime import datetime

# Local imports
from data_loader import DREAMERLoader, load_dreamer_dataset
from preprocessing import preprocess_dataset, EEGPreprocessor
from feature_extraction import extract_features_dataset, FeatureExtractor
from trainer import FusionTrainer
from visualize import create_results_summary, plot_frequency_bands_importance


def print_banner():
    banner = """
    ╔══════════════════════════════════════════════════════════════════════╗
    ║                                                                      ║
    ║     ██████╗ ███████╗███████╗██████╗     ███████╗██╗   ██╗███████╗   ║
    ║     ██╔══██╗██╔════╝██╔════╝██╔══██╗    ██╔════╝██║   ██║██╔════╝   ║
    ║     ██║  ██║█████╗  █████╗  ██████╔╝    █████╗  ██║   ██║███████╗   ║
    ║     ██║  ██║██╔══╝  ██╔══╝  ██╔═══╝     ██╔══╝  ██║   ██║╚════██║   ║
    ║     ██████╔╝███████╗███████╗██║         ██║     ╚██████╔╝███████║   ║
    ║     ╚═════╝ ╚══════╝╚══════╝╚═╝         ╚═╝      ╚═════╝ ╚══════╝   ║
    ║                                                                      ║
    ║              EEG DEEP FUSION MODEL FOR AFFECT RECOGNITION            ║
    ║                                                                      ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def parse_args():
    parser = argparse.ArgumentParser(description='Train EEG Deep Fusion Model')
    
    parser.add_argument('--data_path', type=str, default='DREAMER.mat',
                        help='Path to DREAMER.mat dataset')
    parser.add_argument('--task', type=str, default='valence',
                        choices=['valence', 'arousal', 'dominance'],
                        help='Emotion to classify')
    parser.add_argument('--n_folds', type=int, default=5,
                        help='Number of cross-validation folds')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--optimize', action='store_true',
                        help='Run Optuna hyperparameter optimization')
    parser.add_argument('--n_trials', type=int, default=30,
                        help='Number of Optuna trials')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Output directory for results')
    parser.add_argument('--quick_test', action='store_true',
                        help='Quick test with minimal settings')
    parser.add_argument('--save_features', action='store_true',
                        help='Save extracted features to file')
    parser.add_argument('--load_features', type=str, default=None,
                        help='Load pre-extracted features from file')
    
    return parser.parse_args()


def main():
    print_banner()
    args = parse_args()
    
    # Quick test mode
    if args.quick_test:
        print("\n🔧 QUICK TEST MODE - Using minimal settings")
        args.n_folds = 2
        args.epochs = 5
        args.n_trials = 3
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'{args.task}_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n📁 Output directory: {output_dir}")
    print(f"🎯 Task: {args.task.upper()} classification")
    print(f"🔄 Cross-validation: {args.n_folds}-fold")
    print(f"📈 Max epochs: {args.epochs}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"💻 Device: {device}")
    if device == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    start_time = time.time()
    
    # =========================================================================
    # STEP 1: DATA LOADING
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING")
    print("="*60)
    
    if args.load_features:
        print(f"Loading pre-extracted features from {args.load_features}...")
        with open(args.load_features, 'rb') as f:
            features = pickle.load(f)
        print("✓ Features loaded successfully")
    else:
        loader = DREAMERLoader(args.data_path)
        eeg_data, labels, subjects = loader.extract_all_data(emotion=args.task)
        
        # =====================================================================
        # STEP 2: PREPROCESSING
        # =====================================================================
        print("\n" + "="*60)
        print("STEP 2: PREPROCESSING")
        print("="*60)
        
        segments, seg_labels, seg_subjects = preprocess_dataset(
            eeg_data, labels, subjects,
            window_sec=4.0,
            overlap_sec=2.0,
            sampling_rate=128
        )
        
        # =====================================================================
        # STEP 3: FEATURE EXTRACTION
        # =====================================================================
        print("\n" + "="*60)
        print("STEP 3: FEATURE EXTRACTION")
        print("="*60)
        
        features = extract_features_dataset(
            segments, seg_labels, seg_subjects,
            sampling_rate=128
        )
        
        # Save features if requested
        if args.save_features:
            features_path = os.path.join(output_dir, 'features.pkl')
            with open(features_path, 'wb') as f:
                pickle.dump(features, f)
            print(f"✓ Features saved to {features_path}")
    
    # Print feature info
    print(f"\nFeature dimensions:")
    print(f"  Temporal:    {features['temporal'].shape}")
    print(f"  Spectral 3D: {features['spectral_3d'].shape}")
    print(f"  Statistical: {features['statistical'].shape}")
    print(f"  Labels:      {len(features['labels'])} ({sum(features['labels']==0)} Low, {sum(features['labels']==1)} High)")
    
    # Plot frequency band analysis
    plot_frequency_bands_importance(
        features, features['labels'],
        save_path=os.path.join(output_dir, f'{args.task}_frequency_analysis.png')
    )
    
    # =========================================================================
    # STEP 4: MODEL TRAINING
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 4: MODEL TRAINING")
    print("="*60)
    
    trainer = FusionTrainer(device=device)
    
    # Hyperparameter optimization
    if args.optimize:
        print(f"\n🔍 Running Optuna optimization ({args.n_trials} trials)...")
        opt_results = trainer.optimize_hyperparameters(
            features,
            n_trials=args.n_trials,
            n_folds=min(3, args.n_folds),
            n_epochs=min(20, args.epochs)
        )
        
        # Save optimization results
        opt_path = os.path.join(output_dir, 'optuna_results.pkl')
        with open(opt_path, 'wb') as f:
            pickle.dump({
                'best_params': opt_results['best_params'],
                'best_f1': opt_results['best_f1']
            }, f)
        print(f"✓ Optimization results saved to {opt_path}")
    
    # Cross-validation training
    print(f"\n🏋️ Training with {args.n_folds}-fold cross-validation...")
    cv_results = trainer.cross_validate(
        features,
        n_folds=args.n_folds,
        n_epochs=args.epochs,
        verbose=True
    )
    
    # =========================================================================
    # STEP 5: RESULTS & VISUALIZATION
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 5: RESULTS & VISUALIZATION")
    print("="*60)
    
    summary = create_results_summary(cv_results, args.task, output_dir)
    print(summary)
    
    # Save CV results
    results_path = os.path.join(output_dir, 'cv_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(cv_results, f)
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    elapsed = time.time() - start_time
    
    print("\n" + "="*60)
    print("🎉 TRAINING COMPLETE!")
    print("="*60)
    print(f"\n⏱️  Total time: {elapsed/60:.1f} minutes")
    print(f"📊 Final Results ({args.task.upper()}):")
    print(f"   • Accuracy:  {cv_results['accuracy']:.4f} ± {cv_results['accuracy_std']:.4f}")
    print(f"   • F1 Score:  {cv_results['f1']:.4f} ± {cv_results['f1_std']:.4f}")
    print(f"   • Precision: {cv_results['precision']:.4f}")
    print(f"   • Recall:    {cv_results['recall']:.4f}")
    print(f"\n📁 Results saved to: {output_dir}")
    print(f"   • Confusion Matrix: {args.task}_confusion_matrix.png")
    print(f"   • ROC Curve: {args.task}_roc_curve.png")
    print(f"   • CV Results: {args.task}_cv_results.png")
    print(f"   • Summary: {args.task}_results_summary.txt")
    
    return cv_results


if __name__ == "__main__":
    results = main()
