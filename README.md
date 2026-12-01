# Group 3: AI-Powered Fruit Ripeness and Quality Sorting System

Image-classification system for sorting agricultural fruit (**banana**) into four ripeness/quality categories (`unripe`, `ripe`, `overripe`, `rotten`) with a browser-based webcam + real-time dashboard, `>= 80%` confidence sorting gate (`"Manual Checking Required"` below threshold), consecutive-frame stability debounce, and simulated 16×2 LCD + ESP32 servo readout.

## Dataset & Model Performance

- **Dataset:** [`Sapek007/banana-ripeness`](https://huggingface.co/datasets/Sapek007/banana-ripeness) (`11,793` train / `1,123` valid / `562` test images)
- **Model:** MobileNetV2 (`224×224` RGB `[0, 255]` input with built-in normalization) trained on Google Colab T4 GPU
- **Test Accuracy:** **99.11%** (`557 / 562` correct) | **Macro F1:** `0.9913` | **Weighted F1:** `0.9911`
- **80% Confidence Gate:** `95.02%` (`534 / 562`) accepted at **99.81% accuracy**; `4.98%` (`28 / 562`) routed to manual checking

## Repository Structure

- `web/` — TensorFlow.js webcam + photo upload classifier, real-time dashboard, CSV history export, simulated 16×2 LCD & servo chute
- `model/` — Exported `tfjs_model/` (`model.json` + shards), `best_model.keras`, `model.tflite`, and `metadata.json`
- `evaluation/` — `metrics.json`, `confusion_matrix.png`, `confidence_distribution.png`, `training_history.png`, `sample_predictions.png`
- `training/` — `train_fruit_ripeness.py` and `colab_session.ipynb`
- `server/` — `serve.py` dual HTTP (`8000`) / optional HTTPS (`8443`) server

## Quick Start

```bash
python server/serve.py
```

Then open `http://localhost:8000` in your browser.

To enable live webcam testing over LAN or Radmin VPN (where browsers require HTTPS), generate a local self-signed certificate first:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 365 \
  -keyout server/key.pem -out server/cert.pem \
  -subj "/CN=26.75.75.81" \
  -addext "subjectAltName=IP:26.75.75.81,IP:127.0.0.1,DNS:localhost"
```
