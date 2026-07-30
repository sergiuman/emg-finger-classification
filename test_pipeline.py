"""
Verification and Integration Pipeline Test
Tests data simulator, DSP block processing, 2-stage neural net training, and classification accuracy.
"""

import numpy as np
import os
from emg_processor import EMGProcessor, BLOCK_SIZE, NUM_EMG_CHANNELS
from emg_simulator import EMGSimulator
from emg_classifier import TwoStageEMGClassifier

def test_dsp_and_classifier():
    print("--- Running Pipeline Test ---")
    
    # 1. Test DSP Processor
    processor = EMGProcessor()
    sim = EMGSimulator()
    
    emg_block, force_block = sim.generate_finger_emg_block("Index", effort_level=0.4)
    res = processor.process_block(emg_block, force_block)
    
    assert res["raw_emg"].shape == (BLOCK_SIZE, NUM_EMG_CHANNELS), f"Unexpected raw_emg shape: {res['raw_emg'].shape}"
    assert res["emg_rms"].shape == (NUM_EMG_CHANNELS,), f"Unexpected emg_rms shape: {res['emg_rms'].shape}"
    assert len(res["force_norm"]) == 4, f"Unexpected force shape: {len(res['force_norm'])}"
    print("✓ DSP block processing test passed.")

    # 2. Test Classifier Training
    session = sim.generate_trial_session(subject_id=1, trial_type="training", num_blocks=160)
    emg_raw = session["emg"]
    targets = session["targets"]
    
    X_rms = []
    y_targets = []
    num_blocks = len(targets)
    for b in range(num_blocks):
        sub_emg = emg_raw[b*512:(b+1)*512]
        r = processor.process_block(sub_emg)
        X_rms.append(r["emg_rms"])
        y_targets.append(targets[b])

    X_rms = np.array(X_rms)
    
    clf = TwoStageEMGClassifier(input_dim=12, hidden_dim=20, output_dim=4, threshold=0.35)
    train_res = clf.train(X_rms, y_targets, epochs=300, learning_rate=0.05, verbose=False)
    
    eval_res = clf.evaluate(X_rms, y_targets)
    print(f"✓ Model Training Loss: {train_res['loss_history'][-1]:.6f}")
    print(f"✓ Training Set Accuracy: {eval_res['accuracy']*100:.2f}% ({eval_res['correct']}/{eval_res['total']})")
    
    assert eval_res["accuracy"] > 0.85, f"Training accuracy should be > 85%, got {eval_res['accuracy']}"
    
    # 3. Test Prediction Output Format
    sample_pred = clf.predict(X_rms[10])
    assert "class_name" in sample_pred
    assert "binary_output" in sample_pred
    assert "linear_output" in sample_pred
    print(f"✓ Prediction test passed. Sample prediction for '{y_targets[10]}': {sample_pred['class_name']} -> Binary: {sample_pred['binary_output']}")

    print("--- ALL PIPELINE TESTS PASSED SUCCESSFULLY! ---")

if __name__ == "__main__":
    test_dsp_and_classifier()
