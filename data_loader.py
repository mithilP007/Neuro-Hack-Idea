"""
EEG Data Loader for DREAMER Dataset
====================================
Loads and processes the DREAMER dataset for emotion recognition.

Reference:
Katsigiannis, S., & Ramzan, N. (2018). DREAMER: A database for emotion 
recognition through EEG and ECG signals from wireless low-cost off-the-shelf devices.
IEEE Journal of Biomedical and Health Informatics, 22(1), 98-107.
"""

import numpy as np
import scipy.io as sio
from typing import Dict, List, Tuple, Optional
import os


class DREAMERLoader:
    """
    Load and extract data from DREAMER.mat dataset.
    
    Dataset structure:
    - 23 subjects
    - 18 stimuli (film clips) per subject
    - 14 EEG channels (Emotiv EPOC)
    - 128 Hz sampling rate
    - Labels: Valence, Arousal, Dominance (1-5 scale)
    """
    
    def __init__(self, mat_path: str):
        """
        Args:
            mat_path: Path to DREAMER.mat file
        """
        self.mat_path = mat_path
        self.sampling_rate = 128  # Hz
        self.n_channels = 14
        
        # Emotiv EPOC channel names
        self.channel_names = [
            'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1',
            'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'
        ]
        
        self.data = None
        self._loaded = False
        
    def load(self) -> None:
        """Load the DREAMER.mat file."""
        print(f"Loading DREAMER dataset from {self.mat_path}...")
        self.data = sio.loadmat(self.mat_path, simplify_cells=True)
        self.dreamer = self.data['DREAMER']
        self._loaded = True
        print(f"✓ Loaded successfully. Found {len(self.dreamer['Data'])} subjects.")
        
    def get_subject_count(self) -> int:
        """Return number of subjects."""
        if not self._loaded:
            self.load()
        return len(self.dreamer['Data'])
    
    def get_trial_count(self) -> int:
        """Return number of trials per subject."""
        return 18
    
    def get_eeg_data(self, subject_idx: int, trial_idx: int) -> np.ndarray:
        """
        Get EEG data for a specific subject and trial.
        
        Args:
            subject_idx: Subject index (0-22)
            trial_idx: Trial index (0-17)
            
        Returns:
            EEG data array of shape (n_samples, n_channels)
        """
        if not self._loaded:
            self.load()
            
        subject_data = self.dreamer['Data'][subject_idx]
        eeg_stimuli = subject_data['EEG']['stimuli']
        return eeg_stimuli[trial_idx]
    
    def get_baseline_data(self, subject_idx: int) -> np.ndarray:
        """
        Get baseline EEG data for a specific subject.
        
        Args:
            subject_idx: Subject index (0-22)
            
        Returns:
            Baseline EEG data array of shape (n_samples, n_channels)
        """
        if not self._loaded:
            self.load()
            
        subject_data = self.dreamer['Data'][subject_idx]
        return subject_data['EEG']['baseline']
    
    def get_labels(self, subject_idx: int) -> Dict[str, np.ndarray]:
        """
        Get emotion labels for all trials of a subject.
        
        Args:
            subject_idx: Subject index (0-22)
            
        Returns:
            Dictionary with 'valence', 'arousal', 'dominance' arrays (18 values each)
        """
        if not self._loaded:
            self.load()
            
        subject_data = self.dreamer['Data'][subject_idx]
        return {
            'valence': np.array(subject_data['ScoreValence']),
            'arousal': np.array(subject_data['ScoreArousal']),
            'dominance': np.array(subject_data['ScoreDominance'])
        }
    
    def get_binary_labels(self, subject_idx: int, emotion: str = 'valence', 
                          threshold: int = 3) -> np.ndarray:
        """
        Get binary labels (Low: ≤threshold vs High: >threshold).
        Samples with score == threshold are excluded (marked as -1).
        
        Args:
            subject_idx: Subject index
            emotion: 'valence', 'arousal', or 'dominance'
            threshold: Threshold for binary classification (default=3)
            
        Returns:
            Binary labels array (0=Low, 1=High, -1=Neutral/Excluded)
        """
        labels = self.get_labels(subject_idx)
        scores = labels[emotion]
        
        binary = np.full(len(scores), -1, dtype=np.int32)
        binary[scores <= threshold - 1] = 0  # Low (1-2)
        binary[scores >= threshold + 1] = 1  # High (4-5)
        
        return binary
    
    def extract_all_data(self, emotion: str = 'valence', 
                         use_baseline: bool = True) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        """
        Extract all EEG data with binary labels.
        
        Args:
            emotion: Which emotion to classify ('valence', 'arousal', 'dominance')
            use_baseline: Whether to subtract baseline from each trial
            
        Returns:
            Tuple of:
            - List of EEG arrays (variable length each)
            - Labels array
            - Subject IDs array (for leave-one-subject-out CV)
        """
        if not self._loaded:
            self.load()
            
        all_eeg = []
        all_labels = []
        all_subjects = []
        
        n_subjects = self.get_subject_count()
        
        for subj_idx in range(n_subjects):
            binary_labels = self.get_binary_labels(subj_idx, emotion)
            baseline_data = self.get_baseline_data(subj_idx) if use_baseline else None
            
            for trial_idx in range(18):
                label = binary_labels[trial_idx]
                
                # Skip neutral samples
                if label == -1:
                    continue
                    
                eeg = self.get_eeg_data(subj_idx, trial_idx)
                
                # Baseline correction - subtract mean of corresponding baseline
                if use_baseline and baseline_data is not None:
                    try:
                        # baseline_data is a list of 18 arrays, one per trial
                        trial_baseline = baseline_data[trial_idx]
                        if hasattr(trial_baseline, 'shape') and trial_baseline.shape[1] == eeg.shape[1]:
                            baseline_mean = np.mean(trial_baseline, axis=0, keepdims=True)
                            eeg = eeg - baseline_mean
                    except (IndexError, TypeError):
                        pass  # Skip baseline correction if structure is unexpected
                
                all_eeg.append(eeg)
                all_labels.append(label)
                all_subjects.append(subj_idx)
        
        print(f"✓ Extracted {len(all_eeg)} valid trials for {emotion}")
        print(f"  Class distribution: Low={sum(l==0 for l in all_labels)}, High={sum(l==1 for l in all_labels)}")
        
        return all_eeg, np.array(all_labels), np.array(all_subjects)


def load_dreamer_dataset(mat_path: str, emotion: str = 'valence') -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Convenience function to load DREAMER dataset.
    
    Args:
        mat_path: Path to DREAMER.mat
        emotion: Emotion to classify
        
    Returns:
        Tuple of (EEG data list, labels, subject IDs)
    """
    loader = DREAMERLoader(mat_path)
    return loader.extract_all_data(emotion=emotion)


if __name__ == "__main__":
    # Test loading
    loader = DREAMERLoader("DREAMER.mat")
    loader.load()
    
    print(f"\nDataset Statistics:")
    print(f"  Subjects: {loader.get_subject_count()}")
    print(f"  Trials per subject: {loader.get_trial_count()}")
    print(f"  EEG Channels: {loader.n_channels}")
    print(f"  Sampling Rate: {loader.sampling_rate} Hz")
    print(f"  Channel Names: {loader.channel_names}")
    
    # Test extraction
    eeg_data, labels, subjects = loader.extract_all_data(emotion='valence')
    print(f"\nValence classification:")
    print(f"  Total samples: {len(labels)}")
    print(f"  Sample shapes: {[e.shape for e in eeg_data[:3]]}")
