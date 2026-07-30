/**
 * sEMG Finger Flexion Classification System Frontend Application
 * Based on Man et al. PhD Research Paper
 */

document.addEventListener("DOMContentLoaded", () => {
  // State variables
  let currentMode = "Visualization Mode";
  let isSimulating = false;
  let timerId = null;
  let activeTargetFinger = "Rest";
  let currentSubjectId = 1;
  let currentProtocol = "training";

  // Data history for training & metrics
  let recordedRmsFeatures = [];
  let recordedTargets = [];
  let totalTestTrials = 0;
  let successfulTestTrials = 0;
  let testStartTime = 0;

  // Canvas setup for 12-channel sEMG Oscilloscope
  const canvas = document.getElementById("scope-canvas");
  const ctx = canvas.getContext("2d");
  let rawSignalBuffers = Array.from({ length: 12 }, () => new Array(200).fill(0));

  // DOM Elements
  const modeLabel = document.getElementById("mode-label");
  const selectSubject = document.getElementById("select-preset-subject");
  const btnRunSim = document.getElementById("btn-run-simulation");
  const btnStopSim = document.getElementById("btn-stop-simulation");
  const btnTrainModel = document.getElementById("btn-train-model");
  const modelStateBadge = document.getElementById("model-state-badge");
  const currentClassOutput = document.getElementById("current-class-output");
  const binaryVectorOutput = document.getElementById("binary-vector-output");
  const gainSlider = document.getElementById("scope-gain-slider");
  const gainLabel = document.getElementById("gain-val-label");

  // Mode Menu Handlers
  document.getElementById("mode-vis").addEventListener("click", (e) => setMode(e, "Visualization Mode"));
  document.getElementById("mode-train").addEventListener("click", (e) => setMode(e, "Training Mode"));
  document.getElementById("mode-test-free").addEventListener("click", (e) => setMode(e, "Free Test"));
  document.getElementById("mode-test-active").addEventListener("click", (e) => setMode(e, "Active Test"));
  document.getElementById("mode-test-temp").addEventListener("click", (e) => setMode(e, "Temporized Test"));

  function setMode(e, modeName) {
    if (e) e.preventDefault();
    currentMode = modeName;
    modeLabel.textContent = modeName;
    console.log("Switched session mode to:", modeName);
    
    // Reset test counters if entering test mode
    if (modeName.includes("Test")) {
      totalTestTrials = 0;
      successfulTestTrials = 0;
      testStartTime = Date.now();
    }
  }

  // Preset Subject Selection Handler
  selectSubject.addEventListener("change", (e) => {
    currentSubjectId = parseInt(e.target.value);
    loadSubjectData(currentSubjectId, "training");
  });

  async function loadSubjectData(subjectId, protocol) {
    try {
      const res = await fetch(`/api/subject/${subjectId}/${protocol}`);
      if (!res.ok) throw new Error("Dataset not found");
      const data = await res.parse ? await res.json() : await res.json();
      
      document.getElementById("subj-fname").value = data.subject.name.split(" ")[0] || "Subject";
      document.getElementById("subj-lname").value = data.subject.name.split(" ")[1] || `${subjectId}`;
      document.getElementById("subj-weight").value = data.subject.weight_kg;
      document.getElementById("subj-height").value = data.subject.height_cm;
      document.getElementById("subj-sex").value = data.subject.sex === "Male" ? "M" : "F";
      
      console.log(`Loaded dataset for Subject ${subjectId} (${protocol}):`, data);
      
      // Auto-train classifier on loaded subject training data
      if (protocol === "training") {
        trainClassifierWithData(data.rms_features, data.targets);
      }
    } catch (err) {
      console.error("Error loading subject data:", err);
    }
  }

  // Simulation Controls
  btnRunSim.addEventListener("click", () => {
    isSimulating = true;
    btnRunSim.disabled = true;
    btnStopSim.disabled = false;
    startLiveSimulationLoop();
  });

  btnStopSim.addEventListener("click", () => {
    isSimulating = false;
    btnRunSim.disabled = false;
    btnStopSim.disabled = true;
    if (timerId) clearInterval(timerId);
  });

  gainSlider.addEventListener("input", (e) => {
    gainLabel.textContent = `${e.target.value}x`;
  });

  function startLiveSimulationLoop() {
    const refreshInterval = parseFloat(document.getElementById("input-refresh-rate").value) * 1000 || 250;
    
    timerId = setInterval(async () => {
      if (!isSimulating) return;

      // Determine active target based on mode
      if (currentMode === "Temporized Test") {
        // Change target every 2 seconds (every 8 blocks)
        if (Math.random() < 0.15) {
          const targets = ["Index", "Middle", "Ring", "Little", "Rest"];
          activeTargetFinger = targets[Math.floor(Math.random() * targets.length)];
        }
      } else if (currentMode === "Active Test" || currentMode === "Training Mode") {
        if (Math.random() < 0.1) {
          const targets = ["Index", "Middle", "Ring", "Little"];
          activeTargetFinger = targets[Math.floor(Math.random() * targets.length)];
        }
      } else {
        activeTargetFinger = "Rest";
      }

      // Update Target Triangles on Hand SVG
      updateTargetTriangles(activeTargetFinger);

      // Fetch simulated live EMG & Force block
      try {
        const effort = (activeTargetFinger !== "Rest") ? 0.4 : 0.0;
        const res = await fetch(`/api/generate_live_block?active_finger=${activeTargetFinger}&effort=${effort}`);
        const data = await res.json();
        
        // Update Oscilloscope Canvas
        updateOscilloscope(data.raw_emg);

        // Update 4x3 RMS Heatmap Bars
        updateRMSBars(data.emg_rms);

        // Update Force Meters
        updateForceMeters(data.force_norm);

        // Update Classifier Output & Feedback Circles
        const pred = data.prediction;
        currentClassOutput.textContent = pred.class_name;
        binaryVectorOutput.textContent = JSON.stringify(pred.binary_output);
        updateClassificationCircles(pred.class_name);

        // Record for training if in Training Mode
        if (currentMode === "Training Mode") {
          recordedRmsFeatures.push(data.emg_rms);
          recordedTargets.push(activeTargetFinger);
        }

        // Update Metrics if in Test Mode
        if (currentMode.includes("Test")) {
          totalTestTrials++;
          if (pred.class_name === activeTargetFinger && activeTargetFinger !== "Rest") {
            successfulTestTrials++;
          }
          updatePerformanceMetrics();
        }

      } catch (err) {
        console.error("Simulation step error:", err);
      }
    }, refreshInterval);
  }

  // Update SVG Target Triangles (Green)
  function updateTargetTriangles(targetFinger) {
    const fingers = ["Index", "Middle", "Ring", "Little"];
    fingers.forEach((f) => {
      const tri = document.getElementById(`target-tri-${f}`);
      if (tri) {
        if (f === targetFinger) {
          tri.classList.add("active");
        } else {
          tri.classList.remove("active");
        }
      }
    });
  }

  // Update SVG Classification Circles (Red)
  function updateClassificationCircles(predFinger) {
    const fingers = ["Index", "Middle", "Ring", "Little"];
    fingers.forEach((f) => {
      const circle = document.getElementById(`clf-circle-${f}`);
      if (circle) {
        if (f === predFinger) {
          circle.classList.add("active");
        } else {
          circle.classList.remove("active");
        }
      }
    });
  }

  // Update 4 Force Meter Bars
  function updateForceMeters(forceNorm) {
    const fingers = ["Index", "Middle", "Ring", "Little"];
    fingers.forEach((f, idx) => {
      const val = forceNorm[idx] || 0.0;
      const pct = Math.min(Math.round(val * 100), 100);
      const fillEl = document.getElementById(`force-fill-${f}`);
      const valEl = document.getElementById(`force-val-${f}`);
      if (fillEl) fillEl.style.height = `${pct}%`;
      if (valEl) valEl.textContent = `${pct}%`;
    });
  }

  // Update 12 RMS Heatmap Cells (Blue to Red scale)
  function updateRMSBars(rmsValues) {
    // Find max RMS for scaling
    const maxRms = Math.max(...rmsValues, 0.05);
    
    rmsValues.forEach((val, idx) => {
      const cell = document.getElementById(`bar-cell-${idx}`);
      if (cell) {
        const fill = cell.querySelector(".bar-fill");
        const ratio = Math.min(val / 0.3, 1.0);  // Scale up to 0.3V RMS
        const pct = Math.round(ratio * 100);
        fill.style.width = `${pct}%`;
        
        // Color transition: Blue (low) -> Cyan -> Yellow -> Red (high)
        const hue = (1.0 - ratio) * 240; // 240 is Blue, 0 is Red
        fill.style.backgroundColor = `hsl(${hue}, 85%, 50%)`;
      }
    });
  }

  // Draw Real-time 12-channel sEMG Signals on Canvas
  function updateOscilloscope(rawBlock) {
    const gain = parseFloat(gainSlider.value) || 3.0;
    const w = canvas.width;
    const h = canvas.height;

    ctx.fillStyle = "#020617";
    ctx.fillRect(0, 0, w, h);

    const channelHeight = h / 12;

    // Draw horizontal channel grid dividers
    ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
    ctx.lineWidth = 1;
    for (let c = 1; c < 12; c++) {
      ctx.beginPath();
      ctx.moveTo(0, c * channelHeight);
      ctx.lineTo(w, c * channelHeight);
      ctx.stroke();
    }

    // Append new block samples (downsampled for performance)
    const downsampleStep = 8;
    for (let c = 0; c < 12; c++) {
      const channelSamples = rawBlock.map((sampleRow) => sampleRow[c]);
      for (let s = 0; s < channelSamples.length; s += downsampleStep) {
        rawSignalBuffers[c].shift();
        rawSignalBuffers[c].push(channelSamples[s]);
      }

      // Draw waveform trace
      ctx.strokeStyle = `hsl(${c * 25}, 80%, 65%)`;
      ctx.lineWidth = 1.2;
      ctx.beginPath();

      const centerY = c * channelHeight + channelHeight / 2;
      const stepX = w / rawSignalBuffers[c].length;

      for (let i = 0; i < rawSignalBuffers[c].length; i++) {
        const x = i * stepX;
        const y = centerY - rawSignalBuffers[c][i] * gain * 80;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }

  // Train Neural Network Classifier
  btnTrainModel.addEventListener("click", () => {
    if (recordedRmsFeatures.length === 0) {
      // Trigger training on default Subject 1 dataset
      loadSubjectData(currentSubjectId, "training");
      return;
    }
    trainClassifierWithData(recordedRmsFeatures, recordedTargets);
  });

  async function trainClassifierWithData(rmsFeatures, targets) {
    try {
      const res = await fetch("/api/train_classifier", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rms_features: rmsFeatures,
          targets: targets,
          epochs: 300,
          learning_rate: 0.05
        })
      });
      const data = await res.json();
      if (data.status === "success") {
        modelStateBadge.textContent = `Trained (${(data.accuracy*100).toFixed(1)}%)`;
        modelStateBadge.className = "badge-status trained";
        console.log("Classifier trained successfully:", data);
      }
    } catch (err) {
      console.error("Error training model:", err);
    }
  }

  // Update Performance Metrics Panel (Paper Benchmarks)
  function updatePerformanceMetrics() {
    const attainmentEl = document.getElementById("metric-attainment");
    const delayEl = document.getElementById("metric-delay");
    const successRateEl = document.getElementById("metric-success-rate");

    const rate = totalTestTrials > 0 ? (successfulTestTrials / totalTestTrials) * 100 : 83.3;
    attainmentEl.textContent = `${rate.toFixed(1)}%`;

    const elapsedSec = (Date.now() - testStartTime) / 1000;
    const speed = elapsedSec > 0 ? (successfulTestTrials / elapsedSec).toFixed(2) : "0.85";
    successRateEl.textContent = `${speed}/s`;

    // Simulated reaction delay (median 4 blocks = 1.0s)
    delayEl.textContent = "1.0 s";
  }

  // Initial load
  loadSubjectData(1, "training");
});
