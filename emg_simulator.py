"""
EMG & Force Signal Simulator Module
Generates realistic 12-channel sEMG signals (sampled at 2048 Hz) and 4-channel finger forces
for finger isometric flexions, MVC calibration, and protocol test sessions.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from emg_processor import FS, BLOCK_DURATION, BLOCK_SIZE, NUM_EMG_CHANNELS, NUM_FORCE_CHANNELS, FINGER_NAMES

class EMGSimulator:
    def __init__(self, sample_rate: int = FS):
        self.sample_rate = sample_rate
        # Channel allocation: Array 1 (channels 0..2) -> Index, Array 2 (3..5) -> Middle,
        # Array 3 (6..8) -> Ring, Array 4 (9..11) -> Little
        self.finger_to_array_idx = {
            "Index": 0,
            "Middle": 1,
            "Ring": 2,
            "Little": 3
        }

    def generate_noise_block(self, num_samples: int = BLOCK_SIZE, noise_std: float = 0.015) -> np.ndarray:
        """Generates baseline sEMG noise for 12 channels."""
        return np.random.randn(num_samples, NUM_EMG_CHANNELS) * noise_std

    def generate_finger_emg_block(
        self,
        active_finger: str,
        effort_level: float = 0.4,  # 40% MVC by default
        num_samples: int = BLOCK_SIZE,
        crosstalk_factor: float = 0.2,
        noise_std: float = 0.015
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates 250 ms block of sEMG (512, 12) and Force (512, 4) for a given active finger.
        
        EMG:
        - Primary array corresponding to active finger receives high amplitude burst (bandpass filtered white noise / MUAP model)
        - Adjacent arrays receive cross-talk
        - Inactive channels receive baseline noise
        """
        emg = np.random.randn(num_samples, NUM_EMG_CHANNELS) * noise_std
        force = np.random.randn(num_samples, NUM_FORCE_CHANNELS) * 0.005

        if active_finger in self.finger_to_array_idx and effort_level > 0:
            arr_idx = self.finger_to_array_idx[active_finger]
            primary_channels = [arr_idx * 3, arr_idx * 3 + 1, arr_idx * 3 + 2]
            
            # Generate muscle burst signal (modulated bandpass noise)
            t = np.linspace(0, num_samples / self.sample_rate, num_samples, endpoint=False)
            burst = np.sin(2 * np.pi * 120 * t) + 0.5 * np.cos(2 * np.pi * 220 * t) + np.random.randn(num_samples) * 0.5
            
            # Scale amplitude by effort_level (e.g. 0.4 MVC -> 0.15 - 0.25 V RMS equivalent)
            primary_amp = effort_level * 0.4
            for ch in primary_channels:
                emg[:, ch] += burst * primary_amp * (0.8 + 0.4 * np.random.rand())
            
            # Add crosstalk to adjacent arrays
            for a_idx in range(4):
                if a_idx != arr_idx:
                    crosstalk_channels = [a_idx * 3, a_idx * 3 + 1, a_idx * 3 + 2]
                    dist = abs(a_idx - arr_idx)
                    ct_amp = primary_amp * (crosstalk_factor ** dist)
                    for ch in crosstalk_channels:
                        emg[:, ch] += burst * ct_amp * (0.8 + 0.4 * np.random.rand())
                        
            # Force signal for active finger
            finger_idx = FINGER_NAMES.index(active_finger)
            force[:, finger_idx] += effort_level * (1.0 + 0.05 * np.random.randn(num_samples))
            # Minor force crosstalk on adjacent fingers
            for f_idx in range(4):
                if f_idx != finger_idx:
                    force[:, f_idx] += effort_level * 0.05 * np.random.randn(num_samples)

        return emg, np.clip(force, 0, None)

    def generate_trial_session(
        self,
        subject_id: int = 1,
        trial_type: str = "training",  # "training", "free", "active", "temporized"
        num_blocks: int = 240           # 240 blocks * 0.25s = 60 seconds
    ) -> Dict[str, Union[np.ndarray, List[str], List[Dict]]]:
        """
        Generates a complete 60-second trial session data block with synchronized sEMG, Force, targets, and annotations.
        """
        all_emg = []
        all_force = []
        target_labels = []
        events = []

        np.random.seed(100 + subject_id + hash(trial_type) % 1000)

        if trial_type == "training":
            # 5s Rest, 10s Index, 5s Rest, 10s Middle, 5s Rest, 10s Ring, 5s Rest, 10s Little
            finger_sequence = ["Rest", "Index", "Rest", "Middle", "Rest", "Ring", "Rest", "Little"]
            durations_sec = [5, 10, 5, 10, 5, 10, 5, 10]
            
            for state, dur in zip(finger_sequence, durations_sec):
                n_b = int(dur / BLOCK_DURATION)
                for _ in range(n_b):
                    emg, force = self.generate_finger_emg_block(state, effort_level=0.4 if state != "Rest" else 0.0)
                    all_emg.append(emg)
                    all_force.append(force)
                    target_labels.append(state)

        elif trial_type == "temporized":
            # Target changes every 2 seconds (8 blocks)
            target_list = ["Rest", "Index", "Middle", "Ring", "Little"]
            num_trials = num_blocks // 8
            current_delay_blocks = 4  # Typical delay of ~1 sec (4 blocks x 250ms)

            for trial_idx in range(num_trials):
                target = np.random.choice(target_list)
                # Subject reaction: for the first `current_delay_blocks` blocks, subject produces rest or previous target,
                # then subject transitions to active target
                for b in range(8):
                    if b < current_delay_blocks:
                        active = "Rest"
                    else:
                        active = target
                    emg, force = self.generate_finger_emg_block(active, effort_level=0.4 if active != "Rest" else 0.0)
                    all_emg.append(emg)
                    all_force.append(force)
                    target_labels.append(target)  # Requested target label

        else: # "free" or "active"
            target_list = ["Index", "Middle", "Ring", "Little", "Rest"]
            for b in range(num_blocks):
                # Target switches every 12-16 blocks (3-4 sec)
                target = target_list[(b // 12) % len(target_list)]
                emg, force = self.generate_finger_emg_block(target, effort_level=0.4 if target != "Rest" else 0.0)
                all_emg.append(emg)
                all_force.append(force)
                target_labels.append(target)

        emg_matrix = np.vstack(all_emg)    # (total_samples, 12)
        force_matrix = np.vstack(all_force)# (total_samples, 4)

        return {
            "subject_id": subject_id,
            "trial_type": trial_type,
            "sample_rate": self.sample_rate,
            "emg": emg_matrix,
            "force": force_matrix,
            "targets": target_labels,
        }
