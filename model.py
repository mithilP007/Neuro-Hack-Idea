"""
DEEP FUSION ARCHITECTURE FOR EEG AFFECT RECOGNITION
====================================================
Multi-expert fusion model combining temporal, spectral, and statistical pathways.

Architecture:
- Temporal Expert: LSTM-Transformer for sequence dynamics
- Spectral Expert: CNN for frequency-spatial patterns
- Statistical Expert: MLP for hand-crafted features
- Cross-Modal Attention Fusion

References:
- Vaswani, A., et al. (2017). Attention is all you need. NeurIPS.
- Li, X., et al. (2022). EEG-based emotion recognition survey.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class TemporalExpert(nn.Module):
    """
    Expert 1: LSTM-Transformer Fusion for Temporal Dynamics
    Input: (batch, time_steps, features)
    Output: (batch, d_model)
    """
    def __init__(self, input_dim: int = 56, d_model: int = 128, 
                 n_heads: int = 4, lstm_hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        # Project to transformer dimension
        self.projection = nn.Linear(lstm_hidden * 2, d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Temporal attention pooling
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1)
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, time_steps, input_dim)
        lstm_out, _ = self.lstm(x)
        projected = self.projection(lstm_out)
        trans_out = self.transformer(projected)
        
        # Attention pooling
        attn_weights = F.softmax(self.attention(trans_out), dim=1)
        output = (trans_out * attn_weights).sum(dim=1)
        
        return output, attn_weights.squeeze(-1)


class SpectralExpert(nn.Module):
    """
    Expert 2: CNN for Spectro-Spatial Pattern Recognition
    Input: (batch, time_steps, channels, freq_bands)
    Output: (batch, d_model)
    """
    def __init__(self, n_channels: int = 14, n_bands: int = 4, 
                 d_model: int = 128, dropout: float = 0.3):
        super().__init__()
        
        # Input will be (batch, 1, time_steps*channels, bands)
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.Dropout2d(dropout)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ELU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        
        self.fc = nn.Linear(128 * 4, d_model)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, time_steps, channels, bands)
        batch_size = x.shape[0]
        
        # Reshape: (batch, 1, time_steps*channels, bands)
        x = x.view(batch_size, -1, x.shape[-1]).unsqueeze(1)
        
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        x = x.view(batch_size, -1)
        return self.fc(x)


class StatisticalExpert(nn.Module):
    """
    Expert 3: MLP for Statistical Features
    Input: (batch, n_features)
    Output: (batch, d_model)
    """
    def __init__(self, n_features: int, d_model: int = 128, dropout: float = 0.3):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CrossModalAttention(nn.Module):
    """
    Attention mechanism to fuse multiple expert representations.
    """
    def __init__(self, d_model: int, n_experts: int = 3):
        super().__init__()
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        
        self.gate = nn.Sequential(
            nn.Linear(d_model * n_experts, d_model),
            nn.Tanh(),
            nn.Linear(d_model, n_experts),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, expert_outputs: list) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = expert_outputs[0].shape[0]
        d_model = expert_outputs[0].shape[1]
        
        stacked = torch.stack(expert_outputs, dim=1)  # (batch, n_experts, d_model)
        
        Q = self.query(stacked)
        K = self.key(stacked)
        V = self.value(stacked)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_model ** 0.5)
        attention = F.softmax(scores, dim=-1)
        attended = torch.matmul(attention, V)
        
        concat = stacked.view(batch_size, -1)
        gates = self.gate(concat).unsqueeze(-1)
        
        fused = (attended * gates).sum(dim=1)
        
        return fused, gates.squeeze(-1)


class DeepFusionModel(nn.Module):
    """
    Main Deep Fusion Architecture for EEG Emotion Recognition.
    """
    def __init__(self, temporal_dim: int = 56, n_channels: int = 14, 
                 n_bands: int = 4, n_stat_features: int = 140,
                 d_model: int = 128, n_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        
        # Expert pathways
        self.temporal_expert = TemporalExpert(
            input_dim=temporal_dim, d_model=d_model, dropout=dropout
        )
        self.spectral_expert = SpectralExpert(
            n_channels=n_channels, n_bands=n_bands, d_model=d_model, dropout=dropout
        )
        self.statistical_expert = StatisticalExpert(
            n_features=n_stat_features, d_model=d_model, dropout=dropout
        )
        
        # Fusion layers
        self.cross_modal_attention = CrossModalAttention(d_model, n_experts=3)
        
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU()
        )
        
        # Late fusion with residual
        self.late_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes)
        )
        
        self.n_classes = n_classes
        
    def forward(self, temporal_input: torch.Tensor, 
                spectral_input: torch.Tensor,
                stat_input: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the fusion model.
        
        Args:
            temporal_input: (batch, time_steps, temporal_dim)
            spectral_input: (batch, time_steps, channels, bands)
            stat_input: (batch, n_stat_features)
        """
        # Expert representations
        temporal_repr, temporal_attn = self.temporal_expert(temporal_input)
        spectral_repr = self.spectral_expert(spectral_input)
        stat_repr = self.statistical_expert(stat_input)
        
        # Cross-modal attention fusion
        early_fused, expert_gates = self.cross_modal_attention(
            [temporal_repr, spectral_repr, stat_repr]
        )
        
        # Middle fusion
        middle_fused = self.fusion_mlp(early_fused)
        
        # Late fusion with residual
        late_input = torch.cat([early_fused, middle_fused], dim=1)
        late_fused = self.late_fusion(late_input)
        
        # Classification
        logits = self.classifier(late_fused)
        
        return {
            'logits': logits,
            'expert_gates': expert_gates,
            'temporal_attention': temporal_attn,
            'representations': {
                'temporal': temporal_repr,
                'spectral': spectral_repr,
                'statistical': stat_repr,
                'fused': late_fused
            }
        }
    
    def predict(self, temporal_input: torch.Tensor,
                spectral_input: torch.Tensor,
                stat_input: torch.Tensor) -> torch.Tensor:
        """Get predicted class probabilities."""
        outputs = self.forward(temporal_input, spectral_input, stat_input)
        return F.softmax(outputs['logits'], dim=1)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    model = DeepFusionModel(
        temporal_dim=56,  # 14 channels * 4 bands
        n_channels=14,
        n_bands=4,
        n_stat_features=140,  # 56 band powers + 84 stats
        d_model=128,
        n_classes=2,
        dropout=0.3
    ).to(device)
    
    print(f"\nModel Parameters: {count_parameters(model):,}")
    
    # Test input
    batch_size = 8
    temporal = torch.randn(batch_size, 8, 56).to(device)
    spectral = torch.randn(batch_size, 4, 14, 4).to(device)
    statistical = torch.randn(batch_size, 140).to(device)
    
    outputs = model(temporal, spectral, statistical)
    print(f"\nTest forward pass:")
    print(f"  Logits: {outputs['logits'].shape}")
    print(f"  Expert gates: {outputs['expert_gates'].shape}")
    print(f"  Expert gate values: {outputs['expert_gates'][0].detach().cpu().numpy()}")
