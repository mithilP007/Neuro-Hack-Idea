"""
QUICK TRAINING SCRIPT FOR EEG EMOTION RECOGNITION
================================================
Optimized for speed to generate metrics quickly.
"""

import numpy as np
import os
import time
from datetime import datetime
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import argparse

# Local imports
from data_loader import DREAMERLoader
from preprocessing import preprocess_dataset
from feature_extraction import extract_features_dataset

def create_quick_features(features):
    # Skip temporal features for speed (they are huge)
    spectral_flat = features['spectral_3d'].reshape(features['spectral_3d'].shape[0], -1)
    statistical = features['statistical']
    X = np.hstack([spectral_flat, statistical])
    return X, features['labels']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='valence', choices=['valence', 'arousal', 'dominance'])
    args = parser.parse_args()
    
    print(f"\n🚀 FULL TRAIN: {args.task.upper()} (All 23 subjects)")
    
    loader = DREAMERLoader('DREAMER.mat')
    # Use full dataset
    eeg_data, labels, subjects = loader.extract_all_data(emotion=args.task)
    
    segments, seg_labels, seg_subjects = preprocess_dataset(
        eeg_data, labels, subjects,
        window_sec=4.0, overlap_sec=2.0
    )
    
    # Feature extraction
    features = extract_features_dataset(segments, seg_labels, seg_subjects)
    X, y = create_quick_features(features)
    
    # Simple model
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1))
    ])
    
    # 5-Fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs = []
    f1s = []
    
    print("Training 5 Folds...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        
        accs.append(accuracy_score(y_val, preds))
        f1s.append(f1_score(y_val, preds, average='weighted'))
        print(f"  Fold {fold+1}: Acc={accs[-1]:.4f}, F1={f1s[-1]:.4f}")
    
    print(f"\nRESULTS FOR {args.task.upper()}:")
    print(f"Mean Accuracy: {np.mean(accs):.4f}")
    print(f"Mean F1 Score: {np.mean(f1s):.4f}")
    
    # Save to a common results file
    with open('quick_results.csv', 'a') as f:
        f.write(f"{args.task},{np.mean(accs):.4f},{np.mean(f1s):.4f}\n")

if __name__ == "__main__":
    main()
