"""
EMG Signal Processing Module
Based on Man et al., "Online classification of electromyographic signals during finger isometric flexion..."

Key specifications:
- Sample rate: 2048 Hz
- Block size: 250 ms (512 samples per channel per block)
- 12 sEMG channels (4 electrode arrays x 3 single differential channels)
- 4 Force channels (Index, Middle, Ring, Little finger)
"""

import numpy as np
from typing import Dict, Tuple, List, Optional

FS = 2048  # Sampling frequency in Hz
BLOCK_DURATION = 0.250  # Block duration in seconds (250 ms)
BLOCK_SIZE = int(FS * BLOCK_DURATION)  # 512 samples
NUM_EMG_CHANNELS = 12  # 4 arrays x 3 SD channels
NUM_FORCE_CHANNELS = 4  # Index, Middle, Ring, Little finger
FINGER_NAMES = ["Index", "Middle", "Ring", "Little"]

class EMGProcessor:
    def __init__(self, sample_rate: int = FS, block_size: int = BLOCK_SIZE):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.mvc_values = {finger: 1.0 for finger in FINGER_NAMES}  # Default MVC baseline

    def set_mvc(self, finger_mvc: Dict[str, float]):
        """Sets Maximum Voluntary Contraction (MVC) calibration values for fingers."""
        for finger in FINGER_NAMES:
            if finger in finger_mvc and finger_mvc[finger] > 0:
                self.mvc_values[finger] = finger_mvc[finger]

    def process_block(
        self, emg_block: np.ndarray, force_block: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        """
        Processes a single block of raw EMG (512 samples x 12 channels) and Force (512 samples x 4 channels).
        
        Steps:
        1. Subtract mean value of each block from each sample (DC offset removal -> Raw EMG).
        2. Compute Root Mean Square (RMS) for each block across the 12 channels.
        3. Mean & MVC normalize force values over the 250 ms block.
        """
        emg_block = np.asarray(emg_block, dtype=np.float64)
        if emg_block.ndim == 1:
            emg_block = emg_block.reshape(-1, NUM_EMG_CHANNELS)

        # 1. Mean Subtraction per channel (DC offset removal)
        emg_means = np.mean(emg_block, axis=0)
        emg_zero_mean = emg_block - emg_means

        # 2. RMS calculation per channel for the block
        # RMS = sqrt( (1/N) * sum( x_i^2 ) )
        emg_rms = np.sqrt(np.mean(emg_zero_mean**2, axis=0))

        # 3. Process Force block if provided
        force_norm = np.zeros(NUM_FORCE_CHANNELS, dtype=np.float64)
        if force_block is not None:
            force_block = np.asarray(force_block, dtype=np.float64)
            if force_block.ndim == 1:
                force_block = force_block.reshape(-1, NUM_FORCE_CHANNELS)
            
            raw_force_means = np.mean(force_block, axis=0)
            for idx, finger in enumerate(FINGER_NAMES):
                mvc = self.mvc_values.get(finger, 1.0)
                force_norm[idx] = np.clip(raw_force_means[idx] / mvc, 0.0, 1.2)

        return {
            "raw_emg": emg_zero_mean,      # (512, 12)
            "emg_rms": emg_rms,            # (12,)
            "force_norm": force_norm,      # (4,)
        }

    @staticmethod
    def rms_4x3_grid(emg_rms: np.ndarray) -> np.ndarray:
        """
        Reshapes 12 RMS values into a 4x3 spatial grid matching the physical layout:
        4 columns (electrode arrays 1 to 4) x 3 rows (single differential channels).
        """
        # Channels 0..2 -> Array 1, Channels 3..5 -> Array 2, etc.
        return emg_rms.reshape(4, 3)
