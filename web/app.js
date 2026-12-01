const MODEL_URL = "../model/tfjs_model/model.json";
const METADATA_URL = "../model/metadata.json";

const SERVO_MAP = {
  unripe: { angle: 30, bin: "BIN 1", lcdTag: "UNRIPE", color: "#2f855a" },
  ripe: { angle: 75, bin: "BIN 2", lcdTag: "RIPE", color: "#c69214" },
  overripe: { angle: 120, bin: "BIN 3", lcdTag: "OVERRIPE", color: "#dd6b20" },
  rotten: { angle: 165, bin: "REJECT", lcdTag: "ROTTEN", color: "#c53030" },
};

const SERVO_IDLE_ANGLE = 90;
const AUTO_LOG_COOLDOWN_MS = 2500;
const INFERENCE_INTERVAL_MS = 100;

const state = {
  model: null,
  metadata: null,
  labels: ["unripe", "ripe", "overripe", "rotten"],
  displayLabels: {
    unripe: "Unripe",
    ripe: "Ripe",
    overripe: "Overripe",
    rotten: "Rotten (Reject)",
  },
  imageSize: 224,
  threshold: 0.8,
  requiredStableFrames: 5,
  stream: null,
  cameraRunning: false,
  paused: false,
  sourceMode: "idle", // "idle" | "webcam" | "photo"
  rafId: null,
  lastInferAt: 0,
  inferBusy: false,

  streakLabel: null,
  streakCount: 0,
  lastAutoLogAt: 0,
  lastAutoLogLabel: null,
  lastPrediction: null,

  stats: {
    total: 0,
    autoSorted: 0,
    manualChecks: 0,
    confidenceSum: 0,
    counts: { unripe: 0, ripe: 0, overripe: 0, rotten: 0 },
  },
  history: [],
};

const els = {
  modelStatusPill: document.getElementById("modelStatusPill"),
  cameraStatusPill: document.getElementById("cameraStatusPill"),
  latencyPill: document.getElementById("latencyPill"),
  sourceModeBadge: document.getElementById("sourceModeBadge"),
  sortingStatusBadge: document.getElementById("sortingStatusBadge"),

  viewportWrap: document.getElementById("viewportWrap"),
  video: document.getElementById("webcamVideo"),
  uploadedPreview: null,
  viewportPlaceholder: document.getElementById("viewportPlaceholder"),
  roiOverlay: document.getElementById("roiOverlay"),
  liveOverlayPill: document.getElementById("liveOverlayPill"),
  overlayClass: document.getElementById("overlayClass"),
  overlayConf: document.getElementById("overlayConf"),

  toggleCameraBtn: document.getElementById("toggleCameraBtn"),
  cameraSelect: document.getElementById("cameraSelect"),
  photoInput: document.getElementById("photoInput"),
  pauseBtn: document.getElementById("pauseBtn"),
  snapshotBtn: document.getElementById("snapshotBtn"),
  mirrorToggle: document.getElementById("mirrorToggle"),
  squareCropToggle: document.getElementById("squareCropToggle"),
  cameraErrorBox: document.getElementById("cameraErrorBox"),

  decisionBanner: document.getElementById("decisionBanner"),
  decisionTitle: document.getElementById("decisionTitle"),
  decisionDetail: document.getElementById("decisionDetail"),

  lcdLine1: document.getElementById("lcdLine1"),
  lcdLine2: document.getElementById("lcdLine2"),
  servoAngleValue: document.getElementById("servoAngleValue"),
  servoTargetLabel: document.getElementById("servoTargetLabel"),
  servoNeedle: document.getElementById("servoNeedle"),

  probBarsContainer: document.getElementById("probBarsContainer"),
  thresholdSlider: document.getElementById("thresholdSlider"),
  thresholdValue: document.getElementById("thresholdValue"),
  thresholdMarkerLabel: document.getElementById("thresholdMarkerLabel"),
  stableFramesSlider: document.getElementById("stableFramesSlider"),
  stableFramesValue: document.getElementById("stableFramesValue"),
  stabilityText: document.getElementById("stabilityText"),
  stabilityFill: document.getElementById("stabilityFill"),

  kpiTotal: document.getElementById("kpiTotal"),
  kpiAvgConf: document.getElementById("kpiAvgConf"),
  kpiAutoSorted: document.getElementById("kpiAutoSorted"),
  kpiManualChecks: document.getElementById("kpiManualChecks"),
  categoryCountsGrid: document.getElementById("categoryCountsGrid"),
  recentCard: document.getElementById("recentCard"),
  historyTableBody: document.getElementById("historyTableBody"),
  exportCsvBtn: document.getElementById("exportCsvBtn"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
};

function pad16(text) {
  return String(text).slice(0, 16).padEnd(16, " ");
}

function updateLcd(line1, line2) {
  els.lcdLine1.textContent = pad16(line1);
  els.lcdLine2.textContent = pad16(line2);
}

function updateServo(angle, label) {
  els.servoAngleValue.textContent = `${angle}\u00B0`;
  els.servoTargetLabel.textContent = label;
  const pct = Math.max(0, Math.min(100, (angle / 180) * 100));
  els.servoNeedle.style.left = `${pct}%`;
}

function showError(msg) {
  if (!msg) {
    els.cameraErrorBox.classList.add("hidden");
    els.cameraErrorBox.textContent = "";
    return;
  }
  els.cameraErrorBox.textContent = msg;
  els.cameraErrorBox.classList.remove("hidden");
}

function buildDynamicPanels() {
  els.probBarsContainer.innerHTML = "";
  els.categoryCountsGrid.innerHTML = "";

  for (const label of state.labels) {
    const info = SERVO_MAP[label] || { color: "#215e3b" };
    const display = state.displayLabels[label] || label;

    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span class="prob-label">${display}</span>
      <div class="prob-track">
        <div class="prob-threshold-line" style="left: ${state.threshold * 100}%"></div>
        <div id="probFill-${label}" class="prob-fill" style="background: ${info.color}"></div>
      </div>
      <span id="probPct-${label}" class="prob-pct">0.0%</span>
    `;
    els.probBarsContainer.appendChild(row);

    const chip = document.createElement("div");
    chip.className = "cat-count-chip";
    chip.innerHTML = `
      <span><span class="cat-dot" style="background: ${info.color}"></span>${display}</span>
      <strong id="catCount-${label}">0</strong>
    `;
    els.categoryCountsGrid.appendChild(chip);
  }
}

function updateThresholdMarkers() {
  const pct = Math.round(state.threshold * 100);
  els.thresholdValue.textContent = `${pct}%`;
  els.thresholdMarkerLabel.textContent = `${pct}%`;
  document.querySelectorAll(".prob-threshold-line").forEach((el) => {
    el.style.left = `${pct}%`;
  });
}

async function initModel() {
  try {
    const metaResp = await fetch(METADATA_URL);
    if (!metaResp.ok) {
      throw new Error(`Failed to fetch metadata.json (${metaResp.status})`);
    }
    state.metadata = await metaResp.json();
    if (Array.isArray(state.metadata.labels) && state.metadata.labels.length > 0) {
      state.labels = state.metadata.labels;
    }
    if (state.metadata.displayLabels) {
      state.displayLabels = state.metadata.displayLabels;
    }
    if (state.metadata.imageSize) {
      state.imageSize = state.metadata.imageSize;
    }
    if (typeof state.metadata.confidenceThreshold === "number") {
      state.threshold = state.metadata.confidenceThreshold;
      els.thresholdSlider.value = String(Math.round(state.threshold * 100));
    }

    buildDynamicPanels();
    updateThresholdMarkers();

    els.modelStatusPill.textContent = "Model: Loading weights...";
    state.model = await tf.loadGraphModel(MODEL_URL);

    // Warm up WebGL shaders with a dummy [0, 255] tensor matching model signature
    const warmupOut = tf.tidy(() => {
      const dummy = tf.zeros([1, state.imageSize, state.imageSize, 3], "float32");
      return state.model.predict(dummy);
    });
    const warmupTensor = Array.isArray(warmupOut) ? warmupOut[0] : warmupOut;
    await warmupTensor.data();
    tf.dispose(warmupOut);

    els.modelStatusPill.textContent = `Model: Ready (${tf.getBackend().toUpperCase()})`;
    els.modelStatusPill.className = "pill pill-ok";
    els.toggleCameraBtn.disabled = false;
    updateLcd("FRUIT SORTER G3", `READY  THR:${Math.round(state.threshold * 100)}%`);
  } catch (err) {
    console.error(err);
    els.modelStatusPill.textContent = "Model: Load Failed";
    els.modelStatusPill.className = "pill pill-error";
    showError(`Could not load TensorFlow.js model: ${err.message}`);
  }
}

async function predictFromElement(sourceEl) {
  const t0 = performance.now();
  const useSquareCrop = els.squareCropToggle.checked;

  const out = tf.tidy(() => {
    let img = tf.browser.fromPixels(sourceEl).toFloat();
    if (useSquareCrop) {
      const [h, w] = img.shape;
      const size = Math.min(h, w);
      const y0 = Math.floor((h - size) / 2);
      const x0 = Math.floor((w - size) / 2);
      img = img.slice([y0, x0, 0], [size, size, 3]);
    }
    const resized = tf.image.resizeBilinear(img, [state.imageSize, state.imageSize]);
    const batched = resized.expandDims(0);
    return state.model.predict(batched);
  });

  const outTensor = Array.isArray(out) ? out[0] : out;
  const probs = Array.from(await outTensor.data());
  tf.dispose(out);

  const latencyMs = Math.round(performance.now() - t0);
  els.latencyPill.textContent = `Inference: ${latencyMs} ms`;

  let topIdx = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[topIdx]) {
      topIdx = i;
    }
  }

  return {
    probs,
    topIndex: topIdx,
    topLabel: state.labels[topIdx],
    topDisplay: state.displayLabels[state.labels[topIdx]] || state.labels[topIdx],
    confidence: probs[topIdx],
    latencyMs,
  };
}

function renderProbabilities(probs) {
  state.labels.forEach((label, idx) => {
    const p = probs[idx] ?? 0;
    const pct = (p * 100).toFixed(1);
    const fill = document.getElementById(`probFill-${label}`);
    const pctEl = document.getElementById(`probPct-${label}`);
    if (fill) fill.style.width = `${Math.min(100, p * 100).toFixed(1)}%`;
    if (pctEl) pctEl.textContent = `${pct}%`;
  });
}

function handlePrediction(result, sourceTag, forceLog = false) {
  state.lastPrediction = result;
  renderProbabilities(result.probs);

  const confPct = (result.confidence * 100).toFixed(1);
  els.liveOverlayPill.classList.remove("hidden");
  els.overlayClass.textContent = result.topDisplay;
  els.overlayConf.textContent = `${confPct}%`;

  const meetsThreshold = result.confidence >= state.threshold;
  const servoInfo = SERVO_MAP[result.topLabel] || {
    angle: SERVO_IDLE_ANGLE,
    bin: "MANUAL",
    lcdTag: result.topLabel.toUpperCase(),
  };

  if (!meetsThreshold) {
    state.streakLabel = null;
    state.streakCount = 0;
    els.stabilityText.textContent = `0 / ${state.requiredStableFrames} frames`;
    els.stabilityFill.style.width = "0%";

    els.decisionBanner.className = "decision-banner state-manual";
    els.decisionTitle.textContent = `Manual Checking Required (${confPct}% < ${Math.round(state.threshold * 100)}%)`;
    els.decisionDetail.textContent = `Top guess: ${result.topDisplay}. Confidence is below threshold — automatic sorting prevented.`;

    els.sortingStatusBadge.textContent = "Manual Check";
    els.sortingStatusBadge.className = "badge badge-warn";

    updateLcd(`${servoInfo.lcdTag} ${confPct}%`, "MANUAL CHECK!");
    updateServo(SERVO_IDLE_ANGLE, "Locked / Manual Check");

    if (forceLog) {
      logClassification(result, sourceTag, false, "Manual Checking Required");
    }
    return;
  }

  // Confidence >= threshold: update consecutive-frame stability counter
  if (sourceTag === "Photo") {
    state.streakLabel = result.topLabel;
    state.streakCount = state.requiredStableFrames;
  } else if (state.streakLabel === result.topLabel) {
    state.streakCount = Math.min(state.requiredStableFrames, state.streakCount + 1);
  } else {
    state.streakLabel = result.topLabel;
    state.streakCount = 1;
  }

  const ratioPct = Math.round((state.streakCount / state.requiredStableFrames) * 100);
  els.stabilityText.textContent = `${state.streakCount} / ${state.requiredStableFrames} frames`;
  els.stabilityFill.style.width = `${ratioPct}%`;

  const isStable = state.streakCount >= state.requiredStableFrames;
  if (!isStable) {
    els.decisionBanner.className = "decision-banner state-idle";
    els.decisionTitle.textContent = `Stabilizing: ${result.topDisplay} (${confPct}%)`;
    els.decisionDetail.textContent = `Holding prediction (${state.streakCount}/${state.requiredStableFrames} consecutive frames) before activating servo.`;
    els.sortingStatusBadge.textContent = "Stabilizing";
    els.sortingStatusBadge.className = "badge";
    updateLcd(`${servoInfo.lcdTag} ${confPct}%`, `HOLD ${state.streakCount}/${state.requiredStableFrames}`);
    updateServo(SERVO_IDLE_ANGLE, "Waiting for Stability");
    return;
  }

  // Accepted & stable -> activate simulated servo sort
  const isReject = result.topLabel === "rotten";
  els.decisionBanner.className = `decision-banner ${isReject ? "state-reject" : "state-auto"}`;
  els.decisionTitle.textContent = `AUTO SORT \u2192 ${result.topDisplay} (${confPct}%)`;
  els.decisionDetail.textContent = `Accepted (\u2265 ${Math.round(state.threshold * 100)}%). ESP32 servo directed to ${servoInfo.bin} (${servoInfo.angle}\u00B0).`;
  els.sortingStatusBadge.textContent = `Sorted -> ${servoInfo.bin}`;
  els.sortingStatusBadge.className = "badge badge-ok";

  updateLcd(`${servoInfo.lcdTag} ${confPct}%`, `SORT -> ${servoInfo.bin}`);
  updateServo(servoInfo.angle, `${servoInfo.bin} (${result.topDisplay})`);

  const now = Date.now();
  const cooldownElapsed = now - state.lastAutoLogAt >= AUTO_LOG_COOLDOWN_MS;
  const labelChanged = state.lastAutoLogLabel !== result.topLabel;

  if (forceLog || (sourceTag === "Webcam" && (cooldownElapsed || labelChanged))) {
    state.lastAutoLogAt = now;
    state.lastAutoLogLabel = result.topLabel;
    logClassification(result, sourceTag, true, `Sorted -> ${servoInfo.bin} (${servoInfo.angle}\u00B0)`);
  }
}

function logClassification(result, sourceTag, accepted, actionText) {
  const entry = {
    time: new Date().toLocaleTimeString(),
    source: sourceTag,
    label: result.topLabel,
    display: result.topDisplay,
    confidence: result.confidence,
    accepted,
    action: actionText,
  };

  state.history.unshift(entry);
  if (state.history.length > 200) {
    state.history.pop();
  }

  state.stats.total += 1;
  state.stats.confidenceSum += result.confidence;
  if (accepted) {
    state.stats.autoSorted += 1;
  } else {
    state.stats.manualChecks += 1;
  }
  state.stats.counts[result.topLabel] = (state.stats.counts[result.topLabel] || 0) + 1;

  renderDashboardStats(entry);
}

function renderDashboardStats(latestEntry) {
  els.kpiTotal.textContent = String(state.stats.total);
  els.kpiAutoSorted.textContent = String(state.stats.autoSorted);
  els.kpiManualChecks.textContent = String(state.stats.manualChecks);

  const avg = state.stats.total > 0 ? (state.stats.confidenceSum / state.stats.total) * 100 : 0;
  els.kpiAvgConf.textContent = state.stats.total > 0 ? `${avg.toFixed(1)}%` : "--%";

  for (const label of state.labels) {
    const el = document.getElementById(`catCount-${label}`);
    if (el) el.textContent = String(state.stats.counts[label] || 0);
  }

  if (latestEntry) {
    els.recentCard.innerHTML = `
      <div><strong>${latestEntry.display}</strong> &mdash; ${(latestEntry.confidence * 100).toFixed(1)}%</div>
      <div class="muted-note">${latestEntry.action} &bull; ${latestEntry.source} at ${latestEntry.time}</div>
    `;
  } else {
    els.recentCard.innerHTML = `<p class="muted-note">No classifications logged yet.</p>`;
  }

  if (state.history.length === 0) {
    els.historyTableBody.innerHTML = `<tr><td colspan="5" class="empty-row">Waiting for first logged fruit classification...</td></tr>`;
    els.exportCsvBtn.disabled = true;
    els.clearHistoryBtn.disabled = true;
    return;
  }

  els.exportCsvBtn.disabled = false;
  els.clearHistoryBtn.disabled = false;
  els.historyTableBody.innerHTML = state.history
    .map(
      (row) => `
      <tr>
        <td>${row.time}</td>
        <td>${row.source}</td>
        <td><strong>${row.display}</strong></td>
        <td>${(row.confidence * 100).toFixed(1)}%</td>
        <td>${row.action}</td>
      </tr>`
    )
    .join("");
}

async function populateCameras(selectedId = "") {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoInputs = devices.filter((d) => d.kind === "videoinput");
    els.cameraSelect.innerHTML = "";
    if (videoInputs.length === 0) {
      els.cameraSelect.innerHTML = `<option value="">No Camera Found</option>`;
      els.cameraSelect.disabled = true;
      return;
    }
    videoInputs.forEach((dev, index) => {
      const opt = document.createElement("option");
      opt.value = dev.deviceId;
      opt.textContent = dev.label || `Camera ${index + 1}`;
      if (dev.deviceId === selectedId) opt.selected = true;
      els.cameraSelect.appendChild(opt);
    });
    els.cameraSelect.disabled = false;
  } catch (err) {
    console.warn("enumerateDevices failed:", err);
  }
}

async function startCamera(deviceId = "") {
  showError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Webcam API unavailable. Make sure you opened http://localhost:8000 in a modern browser.");
    return;
  }

  stopCamera(false);
  els.uploadedPreview?.classList.add("hidden");

  try {
    const constraints = {
      audio: false,
      video: deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
        : { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
    };

    state.stream = await navigator.mediaDevices.getUserMedia(constraints);
    els.video.srcObject = state.stream;
    await els.video.play();

    const activeTrack = state.stream.getVideoTracks()[0];
    const activeDeviceId = activeTrack?.getSettings()?.deviceId || deviceId;
    await populateCameras(activeDeviceId);

    state.cameraRunning = true;
    state.paused = false;
    state.sourceMode = "webcam";
    state.streakLabel = null;
    state.streakCount = 0;

    els.viewportPlaceholder.classList.add("hidden");
    els.video.classList.remove("hidden");
    els.roiOverlay.classList.toggle("hidden", !els.squareCropToggle.checked);
    els.toggleCameraBtn.textContent = "Stop Camera";
    els.pauseBtn.disabled = false;
    els.pauseBtn.textContent = "Pause";
    els.snapshotBtn.disabled = false;
    els.cameraStatusPill.textContent = "Camera: Live";
    els.cameraStatusPill.className = "pill pill-ok";
    els.sourceModeBadge.textContent = "Live Webcam";
    els.sourceModeBadge.className = "badge badge-ok";

    scheduleInferenceLoop();
  } catch (err) {
    console.error(err);
    els.cameraStatusPill.textContent = "Camera: Error";
    els.cameraStatusPill.className = "pill pill-error";
    showError(`Camera error (${err.name}): ${err.message}. You can still test using "Upload Photo".`);
  }
}

function stopCamera(resetView = true) {
  if (state.rafId !== null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }
  els.video.srcObject = null;
  state.cameraRunning = false;

  if (resetView) {
    state.sourceMode = "idle";
    els.video.classList.add("hidden");
    els.viewportPlaceholder.classList.remove("hidden");
    els.liveOverlayPill.classList.add("hidden");
    els.toggleCameraBtn.textContent = "Start Camera";
    els.pauseBtn.disabled = true;
    els.snapshotBtn.disabled = true;
    els.cameraStatusPill.textContent = "Camera: Idle";
    els.cameraStatusPill.className = "pill pill-muted";
    els.sourceModeBadge.textContent = "Standby";
    els.sourceModeBadge.className = "badge";
  }
}

function scheduleInferenceLoop() {
  if (!state.cameraRunning) return;

  const step = async (timestamp) => {
    if (!state.cameraRunning) return;
    if (
      !state.paused &&
      !state.inferBusy &&
      state.model &&
      els.video.readyState >= 2 &&
      timestamp - state.lastInferAt >= INFERENCE_INTERVAL_MS
    ) {
      state.inferBusy = true;
      state.lastInferAt = timestamp;
      try {
        const result = await predictFromElement(els.video);
        if (state.cameraRunning && !state.paused) {
          handlePrediction(result, "Webcam", false);
        }
      } catch (err) {
        console.error("Inference error:", err);
      } finally {
        state.inferBusy = false;
      }
    }
    state.rafId = requestAnimationFrame(step);
  };

  state.rafId = requestAnimationFrame(step);
}

async function handlePhotoUpload(file) {
  if (!file || !state.model) return;
  showError("");
  if (state.cameraRunning) {
    stopCamera(false);
  }
  els.video.classList.add("hidden");
  els.toggleCameraBtn.textContent = "Start Camera";
  els.pauseBtn.disabled = true;
  els.cameraStatusPill.textContent = "Camera: Photo Mode";
  els.cameraStatusPill.className = "pill pill-info";
  els.sourceModeBadge.textContent = "Uploaded Photo";
  els.sourceModeBadge.className = "badge";

  const objectUrl = URL.createObjectURL(file);
  if (!els.uploadedPreview) {
    const img = document.createElement("img");
    img.id = "uploadedPreview";
    img.alt = "Uploaded fruit preview";
    img.className = "viewport-media hidden";
    els.viewportWrap.insertBefore(img, els.viewportPlaceholder);
    els.uploadedPreview = img;
  }
  els.uploadedPreview.onload = async () => {
    els.viewportPlaceholder.classList.add("hidden");
    els.uploadedPreview.classList.remove("hidden");
    els.roiOverlay.classList.toggle("hidden", !els.squareCropToggle.checked);
    els.snapshotBtn.disabled = false;
    state.sourceMode = "photo";
    try {
      const result = await predictFromElement(els.uploadedPreview);
      handlePrediction(result, "Photo", true);
    } catch (err) {
      showError(`Could not classify uploaded image: ${err.message}`);
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  };
  els.uploadedPreview.src = objectUrl;
}

function exportHistoryCsv() {
  if (state.history.length === 0) return;
  const header = ["Time", "Source", "Label", "DisplayLabel", "ConfidencePct", "Accepted", "Action"];
  const rows = state.history.map((r) => [
    r.time,
    r.source,
    r.label,
    r.display,
    (r.confidence * 100).toFixed(2),
    r.accepted ? "YES" : "NO",
    `"${r.action.replace(/"/g, '""')}"`,
  ]);
  const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `fruit_sorting_history_${Date.now()}.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

// Event listeners
els.toggleCameraBtn.addEventListener("click", () => {
  if (state.cameraRunning) {
    stopCamera(true);
  } else {
    startCamera(els.cameraSelect.value);
  }
});

els.cameraSelect.addEventListener("change", () => {
  if (state.cameraRunning) {
    startCamera(els.cameraSelect.value);
  }
});

els.photoInput.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (file) {
    handlePhotoUpload(file);
  }
  event.target.value = "";
});

els.pauseBtn.addEventListener("click", () => {
  if (!state.cameraRunning) return;
  state.paused = !state.paused;
  els.pauseBtn.textContent = state.paused ? "Resume" : "Pause";
  els.cameraStatusPill.textContent = state.paused ? "Camera: Paused" : "Camera: Live";
  els.cameraStatusPill.className = state.paused ? "pill pill-warn" : "pill pill-ok";
});

els.snapshotBtn.addEventListener("click", async () => {
  if (!state.model) return;
  if (state.sourceMode === "webcam" && els.video.readyState >= 2) {
    const result = await predictFromElement(els.video);
    handlePrediction(result, "Snapshot", true);
  } else if (state.sourceMode === "photo" && els.uploadedPreview?.complete) {
    const result = await predictFromElement(els.uploadedPreview);
    handlePrediction(result, "Photo", true);
  }
});

els.mirrorToggle.addEventListener("change", () => {
  els.video.classList.toggle("mirrored", els.mirrorToggle.checked);
});

els.squareCropToggle.addEventListener("change", () => {
  els.roiOverlay.classList.toggle("hidden", !els.squareCropToggle.checked);
  if (state.sourceMode === "photo" && els.uploadedPreview?.src) {
    predictFromElement(els.uploadedPreview).then((res) => handlePrediction(res, "Photo", false));
  }
});

els.thresholdSlider.addEventListener("input", () => {
  state.threshold = Number(els.thresholdSlider.value) / 100;
  updateThresholdMarkers();
  if (state.lastPrediction) {
    handlePrediction(state.lastPrediction, state.sourceMode === "photo" ? "Photo" : "Webcam", false);
  }
});

els.stableFramesSlider.addEventListener("input", () => {
  state.requiredStableFrames = Number(els.stableFramesSlider.value);
  els.stableFramesValue.textContent = `${state.requiredStableFrames} ${state.requiredStableFrames === 1 ? "frame" : "frames"}`;
  els.stabilityText.textContent = `${Math.min(state.streakCount, state.requiredStableFrames)} / ${state.requiredStableFrames} frames`;
});

els.exportCsvBtn.addEventListener("click", exportHistoryCsv);

els.clearHistoryBtn.addEventListener("click", () => {
  state.history = [];
  state.stats = {
    total: 0,
    autoSorted: 0,
    manualChecks: 0,
    confidenceSum: 0,
    counts: Object.fromEntries(state.labels.map((l) => [l, 0])),
  };
  renderDashboardStats(null);
});

buildDynamicPanels();
updateThresholdMarkers();
initModel();
