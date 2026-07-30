"""
Pre-packaged Dataset Generator
Creates synthetic benchmark datasets for Subjects 1 to 6 simulating the experimental protocols from the paper.
"""

import os
import json
import numpy as np
from emg_simulator import EMGSimulator
from emg_processor import EMGProcessor, FINGER_NAMES

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

SUBJECTS_INFO = [
    {"id": 1, "name": "Subject 1", "age": 27, "sex": "Male", "weight_kg": 72, "height_cm": 178, "hand": "Right"},
    {"id": 2, "name": "Subject 2", "age": 25, "sex": "Male", "weight_kg": 68, "height_cm": 174, "hand": "Right"},
    {"id": 3, "name": "Subject 3", "age": 29, "sex": "Male", "weight_kg": 75, "height_cm": 182, "hand": "Right"},
    {"id": 4, "name": "Subject 4", "age": 24, "sex": "Male", "weight_kg": 70, "height_cm": 176, "hand": "Right"},
    {"id": 5, "name": "Subject 5", "age": 31, "sex": "Male", "weight_kg": 80, "height_cm": 185, "hand": "Right"},
    {"id": 6, "name": "Subject 6", "age": 24, "sex": "Male", "weight_kg": 66, "height_cm": 171, "hand": "Right"},
]

def generate_all_sample_datasets():
    os.makedirs(DATA_DIR, exist_ok=True)
    simulator = EMGSimulator()
    processor = EMGProcessor()

    print(f"Generating benchmark dataset files in: {DATA_DIR}")

    # Generate MVC calibration values for each subject
    mvc_calibration = {}
    for subj in SUBJECTS_INFO:
        sid = subj["id"]
        mvc_dict = {
            "Index": float(round(15.0 + np.random.rand() * 5.0, 2)),
            "Middle": float(round(18.0 + np.random.rand() * 5.0, 2)),
            "Ring": float(round(12.0 + np.random.rand() * 4.0, 2)),
            "Little": float(round(8.0 + np.random.rand() * 3.0, 2)),
        }
        mvc_calibration[sid] = mvc_dict

        # Generate Training, Free Test, Active Test, and Temporized Test sessions
        protocols = ["training", "free", "active", "temporized"]
        for proto in protocols:
            session_data = simulator.generate_trial_session(subject_id=sid, trial_type=proto, num_blocks=240)
            
            # Process blocks to get RMS features and normalized forces
            emg_raw = session_data["emg"]
            force_raw = session_data["force"]
            targets = session_data["targets"]
            
            processor.set_mvc(mvc_dict)
            
            blocks_rms = []
            blocks_force = []
            num_blocks = len(targets)
            
            for b in range(num_blocks):
                sub_emg = emg_raw[b*512:(b+1)*512]
                sub_force = force_raw[b*512:(b+1)*512]
                res = processor.process_block(sub_emg, sub_force)
                blocks_rms.append(res["emg_rms"].tolist())
                blocks_force.append(res["force_norm"].tolist())

            filename = f"subject_{sid}_{proto}.json"
            filepath = os.path.join(DATA_DIR, filename)

            payload = {
                "subject": subj,
                "mvc": mvc_dict,
                "protocol": proto,
                "num_blocks": num_blocks,
                "block_duration_sec": 0.25,
                "sample_rate": 2048,
                "targets": targets,
                "rms_features": blocks_rms,
                "force_normalized": blocks_force,
            }

            with open(filepath, "w") as f:
                json.dump(payload, f, indent=2)
                
            print(f" Saved: {filename} ({num_blocks} blocks)")

    # Save summary metadata file
    meta_path = os.path.join(DATA_DIR, "dataset_manifest.json")
    with open(meta_path, "w") as f:
        json.dump({"subjects": SUBJECTS_INFO, "mvc_calibration": mvc_calibration}, f, indent=2)
    print("Benchmark dataset generation complete!")

if __name__ == "__main__":
    generate_all_sample_datasets()
