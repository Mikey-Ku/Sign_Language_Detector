# SignLanguage Detector (ASL alphabet, static poses)

This project detects ASL **alphabet** hand signs using **MediaPipe** hand landmarks and a small **PyTorch** MLP.
It includes:
- Webcam data collection to build your own dataset
- Training on CSV landmark datasets
- Real-time inference from your webcam
- Simple image-CNN baseline (optional)

> Default workflow focuses on **landmark-based** models because they train fast and need less data than image CNNs.

## Quickstart

```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2) Install requirements
pip install -r requirements.txt

# 3) Collect some data with your webcam (make a few classes first)
python scripts/collect_data.py --out data/landmarks --classes A B C --samples-per-class 200

# (Optional) Add more classes later:
python scripts/collect_data.py --out data/landmarks --classes D E F --samples-per-class 200 --append

# 4) Train the MLP landmark model
python src/train_landmarks.py --config configs/landmarks.yaml

# 5) Test real-time inference
python src/infer_realtime.py --model runs/landmarks/best.pt --label-map runs/landmarks/labels.json
```

## Project layout

```
signlanguage-detector/
├─ configs/
│  ├─ landmarks.yaml
├─ data/
│  ├─ landmarks/        # CSVs and metadata created by the collector
│  └─ raw/              # (optional) raw image/video data if you explore the CNN baseline
├─ runs/
│  └─ landmarks/        # models, logs, label maps
├─ scripts/
│  ├─ collect_data.py   # webcam collector -> CSV + optional images
├─ src/
│  ├─ data/
│  │  └─ landmark_dataset.py
│  ├─ models/
│  │  ├─ mlp.py
│  │  └─ cnn_baseline.py     # (optional) example if you want to explore images
│  ├─ utils.py
│  ├─ train_landmarks.py
│  ├─ eval_landmarks.py
│  └─ infer_realtime.py
├─ requirements.txt
└─ README.md
```

## Notes
- Landmark model expects 21 keypoints per hand from MediaPipe. We support **one or two hands** by zero-padding.
- For ASL alphabet, collect with **one hand** and make sure the camera sees the full hand. Keep background simple at first.
- If you add dynamic signs (like "J" and "Z"), you’ll need a temporal model (e.g., LSTM/transformer) – not included here.
