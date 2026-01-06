"""
EEG Preprocessing Pipeline
===========================
Signal processing for emotion recognition with bandpass filtering,
artifact removal, and segmentation.

References:
- Zheng, W.L., & Lu, B.L. (2015). Investigating critical frequency bands and 
  channels for EEG-based emotion recognition.
- Butterworth filter implementation based on scipy.signal
"""

import numpy as np
from scipy import signal
from typing import List, Tuple, Optional
import warnings


class EEGPreprocessor:
    """
    Preprocessing pipeline for EEG signals.
    
    Steps:
    1. Bandpass filtering (0.5-45 Hz)
    2. Common Average Reference (CAR)
    3. Z-score normalization
    4. Segmentation into fixed-length windows
    """
    
    def __init__(self, sampling_rate: int = 128):
        self.fs = sampling_rate
        
    def bandpass_filter(self, data: np.ndarray, low: float = 0.5, 
                        high: float = 45.0, order: int = 4) -> np.ndarray:
        """
        Apply Butterworth bandpass filter.
        
        Args:
            data: EEG data (n_samples, n_channels)
            low: Low cutoff frequency (Hz)
            high: High cutoff frequency (Hz)
            order: Filter order
            
        Returns:
            Filtered data
        """
        nyquist = self.fs / 2
        low_norm = low / nyquist
        high_norm = high / nyquist
        
        # Ensure valid frequency range
        low_norm = max(0.001, min(low_norm, 0.99))
        high_norm = max(low_norm + 0.01, min(high_norm, 0.99))
        
        b, a = signal.butter(order, [low_norm, high_norm], btype='band')
        
        # Apply filter with padding to reduce edge effects
        filtered = signal.filtfilt(b, a, data, axis=0, padlen=min(len(data)-1, 3*max(len(a), len(b))))
        
        return filtered
    
    def common_average_reference(self, data: np.ndarray) -> np.ndarray:
        """
        Apply Common Average Reference (CAR).
        Subtracts the mean across all channels at each time point.
        
        Args:
            data: EEG data (n_samples, n_channels)
            
        Returns:
            CAR-referenced data
        """
        mean_ref = np.mean(data, axis=1, keepdims=True)
        return data - mean_ref
    
    def normalize(self, data: np.ndarray, method: str = 'zscore') -> np.ndarray:
        """
        Normalize EEG data.
        
        Args:
            data: EEG data (n_samples, n_channels)
            method: 'zscore' or 'minmax'
            
        Returns:
            Normalized data
        """
        if method == 'zscore':
            mean = np.mean(data, axis=0, keepdims=True)
            std = np.std(data, axis=0, keepdims=True)
            std[std < 1e-8] = 1  # Avoid division by zero
            return (data - mean) / std
        elif method == 'minmax':
            min_val = np.min(data, axis=0, keepdims=True)
            max_val = np.max(data, axis=0, keepdims=True)
            range_val = max_val - min_val
            range_val[range_val < 1e-8] = 1
            return (data - min_val) / range_val
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def segment(self, data: np.ndarray, window_sec: float = 4.0, 
                overlap_sec: float = 2.0) -> np.ndarray:
        """
        Segment EEG data into fixed-length windows.
        
        Args:
            data: EEG data (n_samples, n_channels)
            window_sec: Window length in seconds
            overlap_sec: Overlap between windows in seconds
            
        Returns:
            Segmented data (n_windows, window_samples, n_channels)
        """
        window_samples = int(window_sec * self.fs)
        overlap_samples = int(overlap_sec * self.fs)
        step = window_samples - overlap_samples
        
        n_samples = data.shape[0]
        n_windows = max(1, (n_samples - window_samples) // step + 1)
        
        segments = []
        for i in range(n_windows):
            start = i * step
            end = start + window_samples
            if end <= n_samples:
                segments.append(data[start:end])
        
        if len(segments) == 0:
            # If signal is too short, pad it
            padded = np.zeros((window_samples, data.shape[1]))
            padded[:min(n_samples, window_samples)] = data[:min(n_samples, window_samples)]
            segments.append(padded)
            
        return np.array(segments)
    
    def preprocess(self, data: np.ndarray, window_sec: float = 4.0,
                   overlap_sec: float = 2.0) -> np.ndarray:
        """
        Full preprocessing pipeline.
        
        Args:
            data: Raw EEG data (n_samples, n_channels)
            window_sec: Segment window length
            overlap_sec: Segment overlap
            
        Returns:
            Preprocessed and segmented data (n_windows, window_samples, n_channels)
        """
        # 1. Bandpass filter
        filtered = self.bandpass_filter(data)
        
        # 2. Common Average Reference
        car_data = self.common_average_reference(filtered)
        
        # 3. Normalize
        normalized = self.normalize(car_data)
        
        # 4. Segment
        segments = self.segment(normalized, window_sec, overlap_sec)
        
        return segments


def preprocess_dataset(eeg_list: List[np.ndarray], 
                       labels: np.ndarray,
                       subjects: np.ndarray,
                       window_sec: float = 4.0,
                       overlap_sec: float = 2.0,
                       sampling_rate: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocess entire dataset.
    
    Args:
        eeg_list: List of EEG arrays (variable length)
        labels: Labels for each trial
        subjects: Subject IDs for each trial
        window_sec: Window length in seconds
        overlap_sec: Overlap in seconds
        sampling_rate: Sampling rate
        
    Returns:
        Tuple of:
        - Preprocessed segments (n_total_segments, window_samples, n_channels)
        - Labels for each segment
        - Subject IDs for each segment
    """
    preprocessor = EEGPreprocessor(sampling_rate)
    
    all_segments = []
    all_labels = []
    all_subjects = []
    
    print(f"Preprocessing {len(eeg_list)} trials...")
    
    for i, (eeg, label, subj) in enumerate(zip(eeg_list, labels, subjects)):
        # Preprocess and segment
        segments = preprocessor.preprocess(eeg, window_sec, overlap_sec)
        
        # Each segment inherits the trial label
        n_segments = segments.shape[0]
        all_segments.append(segments)
        all_labels.extend([label] * n_segments)
        all_subjects.extend([subj] * n_segments)
        
        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(eeg_list)} trials...")
    
    all_segments = np.concatenate(all_segments, axis=0)
    all_labels = np.array(all_labels)
    all_subjects = np.array(all_subjects)
    
    print(f"✓ Preprocessing complete: {len(all_labels)} segments")
    print(f"  Segment shape: {all_segments.shape}")
    
    return all_segments, all_labels, all_subjects


if __name__ == "__main__":
    # Test preprocessing
    from data_loader import load_dreamer_dataset
    
    eeg_data, labels, subjects = load_dreamer_dataset("DREAMER.mat", emotion='valence')
    
    # Test on first trial
    preprocessor = EEGPreprocessor(sampling_rate=128)
    segments = preprocessor.preprocess(eeg_data[0])
    print(f"\nTest preprocessing:")
    print(f"  Input shape: {eeg_data[0].shape}")
    print(f"  Output shape: {segments.shape}")
