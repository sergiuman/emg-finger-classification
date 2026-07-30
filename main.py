"""
EMG Signal Processing & Finger Flexion Classification System
FastAPI Web Application Backend
Based on Man et al. (PhD Research Paper)
"""

import os
import json
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Optional, Any

from emg_processor import EMGProcessor, FS, BLOCK_SIZE, NUM_EMG_CHANNELS, NUM_FORCE_CHANNELS, FINGER_NAMES
from emg_simulator import EMGSimulator
from emg_classifier import TwoStageEMGClassifier, CLASSES

app = FastAPI(title="EMG Finger Classification System", version="1.0.0")

# Global instances
processor = EMGProcessor()
simulator = EMGSimulator()
classifier = TwoStageEMGClassifier(input_dim=12, hidden_dim=20, output_dim=4, threshold=0.35)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

class ProcessBlockRequest(BaseModel):
    emg_block: List[List[float]]  # (512, 12)
    force_block: Optional[List[List[float]]] = None  # (512, 4)
    mvc_values: Optional[Dict[str, float]] = None

class TrainModelRequest(BaseModel):
    subject_id: Optional[int] = 1
    rms_features: List[List[float]]  # (N, 12)
    targets: List[str]                # (N,)
    epochs: Optional[int] = 300
    learning_rate: Optional[float] = 0.05

class PredictRequest(BaseModel):
    rms_features: List[float]  # (12,)

class SessionSaveRequest(BaseModel):
    subject_info: Dict[str, Any]
    protocol: str
    num_blocks: int
    rms_data: List[List[float]]
    force_data: List[List[float]]
    targets: List[str]
    predictions: List[str]
    comments: Optional[str] = ""

@app.get("/api/subjects")
def get_subjects():
    manifest_path = os.path.join(DATA_DIR, "dataset_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            return json.load(f)
    return {"subjects": [], "mvc_calibration": {}}

@app.get("/api/subject/{subject_id}/{protocol}")
def get_subject_protocol_data(subject_id: int, protocol: str):
    filename = f"subject_{subject_id}_{protocol}.json"
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail=f"Dataset {filename} not found")
    with open(filepath, "r") as f:
        return json.load(f)

@app.post("/api/process_block")
def process_emg_block(req: ProcessBlockRequest):
    if req.mvc_values:
        processor.set_mvc(req.mvc_values)
    
    emg_arr = np.array(req.emg_block)
    force_arr = np.array(req.force_block) if req.force_block else None
    
    result = processor.process_block(emg_arr, force_arr)
    
    # Run classifier prediction if trained
    pred = classifier.predict(result["emg_rms"])
    
    grid_4x3 = processor.rms_4x3_grid(result["emg_rms"]).tolist()
    
    return {
        "raw_emg": result["raw_emg"].tolist(),
        "emg_rms": result["emg_rms"].tolist(),
        "rms_grid_4x3": grid_4x3,
        "force_norm": result["force_norm"].tolist(),
        "prediction": pred,
    }

@app.post("/api/train_classifier")
def train_classifier(req: TrainModelRequest):
    X = np.array(req.rms_features)
    y = req.targets
    
    if len(X) == 0 or len(y) == 0:
        raise HTTPException(status_code=400, detail="Empty training dataset provided")
        
    train_res = classifier.train(X, y, epochs=req.epochs, learning_rate=req.learning_rate)
    eval_res = classifier.evaluate(X, y)
    
    return {
        "status": "success",
        "loss_history": train_res["loss_history"],
        "accuracy": eval_res["accuracy"],
        "correct": eval_res["correct"],
        "total": eval_res["total"],
    }

@app.post("/api/predict")
def predict_emg(req: PredictRequest):
    rms = np.array(req.rms_features)
    pred = classifier.predict(rms)
    return pred

@app.get("/api/generate_live_block")
def generate_live_block(active_finger: str = "Rest", effort: float = 0.4):
    emg, force = simulator.generate_finger_emg_block(active_finger=active_finger, effort_level=effort)
    res = processor.process_block(emg, force)
    pred = classifier.predict(res["emg_rms"])
    grid_4x3 = processor.rms_4x3_grid(res["emg_rms"]).tolist()

    return {
        "raw_emg": res["raw_emg"].tolist(),
        "emg_rms": res["emg_rms"].tolist(),
        "rms_grid_4x3": grid_4x3,
        "force_norm": res["force_norm"].tolist(),
        "prediction": pred,
        "active_target": active_finger
    }

@app.post("/api/save_session")
def save_session(req: SessionSaveRequest):
    os.makedirs(os.path.join(DATA_DIR, "saved_sessions"), exist_ok=True)
    subj_id = req.subject_info.get("id", "custom")
    filename = f"saved_session_sub_{subj_id}_{req.protocol}.json"
    filepath = os.path.join(DATA_DIR, "saved_sessions", filename)
    
    with open(filepath, "w") as f:
        json.dump(req.dict(), f, indent=2)
        
    return {"status": "saved", "filepath": filepath, "filename": filename}

# Serve static directory
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
def read_root():
    return HTMLResponse(open(os.path.join(static_dir, "index.html")).read())
