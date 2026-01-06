"""
Training Pipeline with Optuna Hyperparameter Optimization
==========================================================
Complete training loop with cross-validation, early stopping,
and hyperparameter tuning.

References:
- Akiba, T., et al. (2019). Optuna: A next-generation hyperparameter 
  optimization framework. KDD.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from typing import Dict, Tuple, Optional, List
import optuna
from optuna.trial import Trial
import warnings
import time

from model import DeepFusionModel, count_parameters


class FusionDataset(Dataset):
    """
    PyTorch Dataset for Deep Fusion Model.
    """
    def __init__(self, temporal: np.ndarray, spectral: np.ndarray,
                 statistical: np.ndarray, labels: np.ndarray):
        self.temporal = torch.FloatTensor(temporal)
        self.spectral = torch.FloatTensor(spectral)
        self.statistical = torch.FloatTensor(statistical)
        self.labels = torch.LongTensor(labels)
        
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'temporal': self.temporal[idx],
            'spectral': self.spectral[idx],
            'statistical': self.statistical[idx],
            'label': self.labels[idx]
        }


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None
        
    def __call__(self, score: float, model: nn.Module):
        if self.best_score is None:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
            self.counter = 0
            
    def load_best_model(self, model: nn.Module):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)


class FusionTrainer:
    """
    Trainer for Deep Fusion Model with Optuna optimization.
    """
    def __init__(self, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
    def create_model(self, temporal_dim: int, n_stat_features: int,
                     d_model: int = 128, dropout: float = 0.3) -> DeepFusionModel:
        """Create model with specified hyperparameters."""
        model = DeepFusionModel(
            temporal_dim=temporal_dim,
            n_channels=14,
            n_bands=4,
            n_stat_features=n_stat_features,
            d_model=d_model,
            n_classes=2,
            dropout=dropout
        ).to(self.device)
        return model
    
    def train_epoch(self, model: nn.Module, dataloader: DataLoader,
                    optimizer: torch.optim.Optimizer, 
                    criterion: nn.Module) -> Tuple[float, float]:
        """Train one epoch."""
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []
        
        for batch in dataloader:
            temporal = batch['temporal'].to(self.device)
            spectral = batch['spectral'].to(self.device)
            statistical = batch['statistical'].to(self.device)
            labels = batch['label'].to(self.device)
            
            optimizer.zero_grad()
            outputs = model(temporal, spectral, statistical)
            loss = criterion(outputs['logits'], labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            preds = outputs['logits'].argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        f1 = f1_score(all_labels, all_preds, average='weighted')
        return total_loss / len(dataloader), f1
    
    @torch.no_grad()
    def validate(self, model: nn.Module, dataloader: DataLoader,
                 criterion: nn.Module) -> Tuple[float, float, Dict]:
        """Validate model."""
        model.eval()
        total_loss = 0
        all_preds, all_labels, all_probs = [], [], []
        all_expert_gates = []
        
        for batch in dataloader:
            temporal = batch['temporal'].to(self.device)
            spectral = batch['spectral'].to(self.device)
            statistical = batch['statistical'].to(self.device)
            labels = batch['label'].to(self.device)
            
            outputs = model(temporal, spectral, statistical)
            loss = criterion(outputs['logits'], labels)
            
            total_loss += loss.item()
            probs = F.softmax(outputs['logits'], dim=1)
            preds = outputs['logits'].argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_expert_gates.extend(outputs['expert_gates'].cpu().numpy())
        
        metrics = {
            'f1': f1_score(all_labels, all_preds, average='weighted'),
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='weighted'),
            'recall': recall_score(all_labels, all_preds, average='weighted'),
            'predictions': np.array(all_preds),
            'labels': np.array(all_labels),
            'probabilities': np.array(all_probs),
            'expert_gates': np.array(all_expert_gates)
        }
        
        return total_loss / len(dataloader), metrics['f1'], metrics
    
    def train(self, model: nn.Module, train_loader: DataLoader,
              val_loader: DataLoader, n_epochs: int = 50,
              lr: float = 1e-3, weight_decay: float = 1e-4,
              patience: int = 10, verbose: bool = True) -> Dict:
        """
        Full training loop.
        
        Returns:
            Training history dictionary
        """
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        criterion = nn.CrossEntropyLoss()
        early_stopping = EarlyStopping(patience=patience)
        
        history = {
            'train_loss': [], 'val_loss': [],
            'train_f1': [], 'val_f1': []
        }
        
        for epoch in range(n_epochs):
            train_loss, train_f1 = self.train_epoch(model, train_loader, optimizer, criterion)
            val_loss, val_f1, val_metrics = self.validate(model, val_loader, criterion)
            
            scheduler.step()
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_f1'].append(train_f1)
            history['val_f1'].append(val_f1)
            
            early_stopping(val_f1, model)
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1:3d}/{n_epochs} | "
                      f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                      f"Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f}")
            
            if early_stopping.early_stop:
                if verbose:
                    print(f"  Early stopping at epoch {epoch+1}")
                break
        
        early_stopping.load_best_model(model)
        
        # Final validation
        _, _, final_metrics = self.validate(model, val_loader, criterion)
        history['final_metrics'] = final_metrics
        
        return history
    
    def cross_validate(self, features: Dict, n_folds: int = 5,
                       n_epochs: int = 50, verbose: bool = True) -> Dict:
        """
        Perform stratified K-fold cross-validation.
        
        Args:
            features: Dictionary with 'temporal', 'spectral', 'statistical', 'labels'
            n_folds: Number of folds
            n_epochs: Epochs per fold
            
        Returns:
            Cross-validation results
        """
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        labels = features['labels']
        
        fold_results = []
        all_preds = np.zeros(len(labels))
        all_probs = np.zeros((len(labels), 2))
        
        print(f"\n{'='*60}")
        print(f"Starting {n_folds}-Fold Cross-Validation")
        print(f"{'='*60}")
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(features['temporal'], labels)):
            print(f"\nFold {fold+1}/{n_folds}")
            print("-" * 40)
            
            # Create datasets
            train_dataset = FusionDataset(
                features['temporal'][train_idx],
                features['spectral'][train_idx],
                features['statistical'][train_idx],
                labels[train_idx]
            )
            val_dataset = FusionDataset(
                features['temporal'][val_idx],
                features['spectral'][val_idx],
                features['statistical'][val_idx],
                labels[val_idx]
            )
            
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32)
            
            # Create and train model
            temporal_dim = features['temporal'].shape[2]
            n_stat_features = features['statistical'].shape[1]
            
            model = self.create_model(temporal_dim, n_stat_features)
            history = self.train(model, train_loader, val_loader, 
                               n_epochs=n_epochs, verbose=verbose)
            
            # Store results
            fold_metrics = history['final_metrics']
            fold_results.append(fold_metrics)
            
            all_preds[val_idx] = fold_metrics['predictions']
            all_probs[val_idx] = fold_metrics['probabilities']
            
            print(f"  Fold {fold+1} - Accuracy: {fold_metrics['accuracy']:.4f} | "
                  f"F1: {fold_metrics['f1']:.4f}")
        
        # Aggregate results
        cv_results = {
            'accuracy': np.mean([r['accuracy'] for r in fold_results]),
            'accuracy_std': np.std([r['accuracy'] for r in fold_results]),
            'f1': np.mean([r['f1'] for r in fold_results]),
            'f1_std': np.std([r['f1'] for r in fold_results]),
            'precision': np.mean([r['precision'] for r in fold_results]),
            'recall': np.mean([r['recall'] for r in fold_results]),
            'all_predictions': all_preds,
            'all_probabilities': all_probs,
            'all_labels': labels,
            'fold_results': fold_results
        }
        
        print(f"\n{'='*60}")
        print("CROSS-VALIDATION RESULTS")
        print(f"{'='*60}")
        print(f"Accuracy: {cv_results['accuracy']:.4f} ± {cv_results['accuracy_std']:.4f}")
        print(f"F1 Score: {cv_results['f1']:.4f} ± {cv_results['f1_std']:.4f}")
        print(f"Precision: {cv_results['precision']:.4f}")
        print(f"Recall: {cv_results['recall']:.4f}")
        
        return cv_results
    
    def optuna_objective(self, trial: Trial, features: Dict, 
                         n_folds: int = 3, n_epochs: int = 20) -> float:
        """Optuna objective function for hyperparameter optimization."""
        # Hyperparameters to optimize
        d_model = trial.suggest_int('d_model', 64, 256, step=32)
        dropout = trial.suggest_float('dropout', 0.2, 0.5)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        labels = features['labels']
        fold_f1s = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(features['temporal'], labels)):
            train_dataset = FusionDataset(
                features['temporal'][train_idx],
                features['spectral'][train_idx],
                features['statistical'][train_idx],
                labels[train_idx]
            )
            val_dataset = FusionDataset(
                features['temporal'][val_idx],
                features['spectral'][val_idx],
                features['statistical'][val_idx],
                labels[val_idx]
            )
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)
            
            temporal_dim = features['temporal'].shape[2]
            n_stat_features = features['statistical'].shape[1]
            
            model = DeepFusionModel(
                temporal_dim=temporal_dim,
                n_channels=14, n_bands=4,
                n_stat_features=n_stat_features,
                d_model=d_model, n_classes=2, dropout=dropout
            ).to(self.device)
            
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            criterion = nn.CrossEntropyLoss()
            
            best_f1 = 0
            for epoch in range(n_epochs):
                self.train_epoch(model, train_loader, optimizer, criterion)
                _, val_f1, _ = self.validate(model, val_loader, criterion)
                best_f1 = max(best_f1, val_f1)
                
                trial.report(val_f1, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            
            fold_f1s.append(best_f1)
        
        return np.mean(fold_f1s)
    
    def optimize_hyperparameters(self, features: Dict, n_trials: int = 30,
                                 n_folds: int = 3, n_epochs: int = 20) -> Dict:
        """Run Optuna hyperparameter optimization."""
        print(f"\n{'='*60}")
        print(f"Starting Optuna Optimization ({n_trials} trials)")
        print(f"{'='*60}")
        
        study = optuna.create_study(
            direction='maximize',
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5)
        )
        
        study.optimize(
            lambda trial: self.optuna_objective(trial, features, n_folds, n_epochs),
            n_trials=n_trials,
            show_progress_bar=True
        )
        
        print(f"\nBest trial:")
        print(f"  Value (F1): {study.best_trial.value:.4f}")
        print(f"  Params: {study.best_trial.params}")
        
        return {
            'best_params': study.best_trial.params,
            'best_f1': study.best_trial.value,
            'study': study
        }


if __name__ == "__main__":
    # Test trainer
    trainer = FusionTrainer()
    
    # Create dummy data
    n_samples = 100
    features = {
        'temporal': np.random.randn(n_samples, 8, 56).astype(np.float32),
        'spectral': np.random.randn(n_samples, 4, 14, 4).astype(np.float32),
        'statistical': np.random.randn(n_samples, 140).astype(np.float32),
        'labels': np.random.randint(0, 2, n_samples)
    }
    
    print("Testing cross-validation...")
    results = trainer.cross_validate(features, n_folds=2, n_epochs=5, verbose=False)
    print(f"Test CV Accuracy: {results['accuracy']:.4f}")
