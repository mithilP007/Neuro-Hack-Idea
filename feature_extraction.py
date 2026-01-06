"""
Feature Extraction for EEG Emotion Recognition
================================================
Extracts spectral, statistical, and temporal features from preprocessed EEG.

Frequency Bands (based on standard EEG literature):
- Delta: 0.5-4 Hz (deep sleep, relaxation)
- Theta: 4-8 Hz (drowsiness, creativity)
- Alpha: 8-13 Hz (relaxation, calmness)
- Beta: 13-30 Hz (active thinking, alertness)

References:
- Zheng, W.L. & Lu, B.L. (2015). Investigating critical frequency bands
- Welch's method for PSD estimation
"""

import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
from typing import Dict, Tuple, Optional
import warnings


class FeatureExtractor:
    """
    Extract multiple feature types from EEG segments.
    """
    
    # Standard EEG frequency bands
    FREQ_BANDS = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30)
    }
    
    def __init__(self, sampling_rate: int = 128, n_channels: int = 14):
        self.fs = sampling_rate
        self.n_channels = n_channels
        
    def compute_psd(self, segment: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Power Spectral Density using Welch's method.
        
        Args:
            segment: EEG segment (n_samples, n_channels)
            
        Returns:
            Tuple of (frequencies, PSD array (n_channels, n_freqs))
        """
        nperseg = min(len(segment), self.fs * 2)  # 2-second windows
        freqs, psd = signal.welch(segment, fs=self.fs, axis=0, nperseg=nperseg)
        return freqs, psd.T  # (n_channels, n_freqs)
    
    def extract_band_power(self, segment: np.ndarray) -> np.ndarray:
        """
        Extract power in each frequency band for each channel.
        
        Args:
            segment: EEG segment (n_samples, n_channels)
            
        Returns:
            Band powers (n_channels, n_bands)
        """
        freqs, psd = self.compute_psd(segment)
        
        band_powers = np.zeros((self.n_channels, len(self.FREQ_BANDS)))
        
        for band_idx, (band_name, (low, high)) in enumerate(self.FREQ_BANDS.items()):
            # Find frequency indices
            idx = np.logical_and(freqs >= low, freqs <= high)
            # Average power in band
            band_powers[:, band_idx] = np.mean(psd[:, idx], axis=1)
        
        return band_powers
    
    def extract_statistical_features(self, segment: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from EEG segment.
        
        Features per channel:
        - Mean, Standard deviation
        - Min, Max
        - Skewness, Kurtosis
        
        Args:
            segment: EEG segment (n_samples, n_channels)
            
        Returns:
            Statistical features (n_channels * 6,)
        """
        features = []
        
        for ch in range(segment.shape[1]):
            ch_data = segment[:, ch]
            features.extend([
                np.mean(ch_data),
                np.std(ch_data),
                np.min(ch_data),
                np.max(ch_data),
                skew(ch_data),
                kurtosis(ch_data)
            ])
        
        return np.array(features)
    
    def extract_spectral_features(self, segment: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract spectral features for the model.
        
        Returns:
        - Reshaped band powers for SpectralExpert: (time_steps, channels, bands)
        - Flattened band powers for statistical input
        """
        band_powers = self.extract_band_power(segment)  # (channels, bands)
        
        # For SpectralExpert CNN: add time dimension
        # We'll split the segment and compute band powers for sub-windows
        n_samples = segment.shape[0]
        n_windows = 4  # Split into 4 time windows
        window_size = n_samples // n_windows
        
        time_band_powers = []
        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            sub_segment = segment[start:end]
            sub_powers = self.extract_band_power(sub_segment)
            time_band_powers.append(sub_powers)
        
        spectral_3d = np.array(time_band_powers)  # (time_steps, channels, bands)
        spectral_flat = band_powers.flatten()  # (channels * bands,)
        
        return spectral_3d, spectral_flat
    
    def extract_temporal_features(self, segment: np.ndarray, 
                                   sub_window_sec: float = 0.5) -> np.ndarray:
        """
        Extract temporal features for LSTM input.
        
        Sub-divides segment into smaller windows and computes band powers.
        
        Args:
            segment: EEG segment (n_samples, n_channels)
            sub_window_sec: Sub-window size in seconds
            
        Returns:
            Temporal features (n_time_steps, channels * bands)
        """
        sub_window_samples = int(sub_window_sec * self.fs)
        n_samples = segment.shape[0]
        n_steps = max(1, n_samples // sub_window_samples)
        
        temporal_features = []
        
        for i in range(n_steps):
            start = i * sub_window_samples
            end = min(start + sub_window_samples, n_samples)
            sub_segment = segment[start:end]
            
            # Compute band powers for this sub-window
            band_powers = self.extract_band_power(sub_segment)
            temporal_features.append(band_powers.flatten())
        
        return np.array(temporal_features)  # (n_time_steps, channels * bands)
    
    def extract_all_features(self, segment: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all feature types from a segment.
        
        Args:
            segment: EEG segment (n_samples, n_channels)
            
        Returns:
            Dictionary with:
            - 'temporal': (n_time_steps, channels * bands) for LSTM
            - 'spectral_3d': (time_steps, channels, bands) for CNN
            - 'statistical': (n_features,) for MLP
        """
        temporal = self.extract_temporal_features(segment)
        spectral_3d, spectral_flat = self.extract_spectral_features(segment)
        statistical = self.extract_statistical_features(segment)
        
        # Combine spectral and statistical for the StatisticalExpert
        combined_stats = np.concatenate([spectral_flat, statistical])
        
        return {
            'temporal': temporal,
            'spectral_3d': spectral_3d,
            'statistical': combined_stats
        }


def extract_features_dataset(segments: np.ndarray, 
                             labels: np.ndarray,
                             subjects: np.ndarray,
                             sampling_rate: int = 128) -> Dict:
    """
    Extract features from all segments.
    
    Args:
        segments: Preprocessed segments (n_segments, n_samples, n_channels)
        labels: Labels for each segment
        subjects: Subject IDs for each segment
        
    Returns:
        Dictionary with all features and metadata
    """
    extractor = FeatureExtractor(sampling_rate, n_channels=segments.shape[2])
    
    all_temporal = []
    all_spectral_3d = []
    all_statistical = []
    
    print(f"Extracting features from {len(segments)} segments using parallel processing...")
    
    from joblib import Parallel, delayed
    
    def process_one(segment):
        features = extractor.extract_all_features(segment)
        return features['temporal'], features['spectral_3d'], features['statistical']
    
    # Process segments in parallel using threads (stable on Windows)
    # Most SciPy/NumPy operations release the GIL, providing speedup
    results = Parallel(n_jobs=-1, prefer="threads", verbose=10)(
        delayed(process_one)(seg) for seg in segments
    )
    
    # Unzip results
    all_temporal, all_spectral_3d, all_statistical = zip(*results)
    
    # Convert to numpy lists for padding
    all_temporal = list(all_temporal)
    all_spectral_3d = list(all_spectral_3d)
    all_statistical = list(all_statistical)
    
    # Pad temporal features to same length
    max_time_steps = max(t.shape[0] for t in all_temporal)
    temporal_padded = np.zeros((len(all_temporal), max_time_steps, all_temporal[0].shape[1]))
    for i, t in enumerate(all_temporal):
        temporal_padded[i, :t.shape[0]] = t
    
    result = {
        'temporal': temporal_padded,
        'spectral_3d': np.array(all_spectral_3d),
        'statistical': np.array(all_statistical),
        'labels': labels,
        'subjects': subjects
    }
    
    print(f"✓ Feature extraction complete:")
    print(f"  Temporal: {result['temporal'].shape}")
    print(f"  Spectral 3D: {result['spectral_3d'].shape}")
    print(f"  Statistical: {result['statistical'].shape}")
    
    return result


if __name__ == "__main__":
    # Test feature extraction
    from data_loader import load_dreamer_dataset
    from preprocessing import EEGPreprocessor
    
    # Load sample data
    eeg_data, labels, subjects = load_dreamer_dataset("DREAMER.mat", emotion='valence')
    
    # Preprocess one trial
    preprocessor = EEGPreprocessor()
    segments = preprocessor.preprocess(eeg_data[0])
    
    # Extract features from one segment
    extractor = FeatureExtractor()
    features = extractor.extract_all_features(segments[0])
    
    print(f"\nTest feature extraction:")
    print(f"  Temporal shape: {features['temporal'].shape}")
    print(f"  Spectral 3D shape: {features['spectral_3d'].shape}")
    print(f"  Statistical shape: {features['statistical'].shape}")
