# WIKA Fire Sprinkler Flow Detector & Allen Key — ML Object Detection Project

This project upgrades the classical OpenCV template-matching prototype into a full **Multi-Modal Machine Learning Object Detection Pipeline** capable of detecting and localizing:
- **Class 0**: `Fire Sprinkler Flow Detector` (WIKA FSFD housings across wall posters, component boards, and workbench close-ups)
- **Class 1**: `Allen Key` (Tamper-resistant L-shaped hex key, including inside reflective ziplock packaging)

## Project Structure

- `WIKA_Flow_Detector_and_Allen_Key_ML_Model.ipynb` — Pre-executed Jupyter Notebook containing the complete dataset exploration, feature engineering, model fine-tuning, evaluation charts, and detection galleries.
- `ml_live_detector.py` — Production live webcam & batch image CLI detector (no template image files required; loads `models/wika_ml_detector.joblib`).
- `train_yolov8.py` — Ready-to-run Ultralytics YOLOv8 fine-tuning script configured for `data/yolo_dataset/data.yaml`.
- `models/wika_ml_detector.joblib` — Trained Soft-Voting ML Ensemble (`RandomForest` + `HistGradientBoosting` + `MLPClassifier` on 336-D features).
- `src/`
  - `ml_detector_core.py` — Multi-cue region proposals, 336-D HOG + Spatial HSV + L-Geometry feature extractor, and Class-Aware NMS.
  - `build_datasets.py` — Data augmentation, hard-negative mining (3,119 ROI samples), and 110-image YOLO dataset exporter.
  - `train_and_evaluate.py` — Hyperparameter fine-tuning, 5-fold cross-validation, mAP@0.50 scene evaluation, and diagnostic plots.
- `outputs/`
  - `charts/` — Benchmark plots, confusion matrix, PR curves, MLP convergence curve, feature importance, and detection galleries.
  - `detections/` — Full-resolution annotated detection images (`det_*.jpg`) and `ml_detection_results.json`.

## Quick Start

### 1. Live Webcam Detection
```powershell
python ml_live_detector.py
```

### 2. Analyze Single Image or Folder
```powershell
python ml_live_detector.py --source data/raw_images
```

### 3. Rebuild Dataset & Retrain ML Ensemble
```powershell
python src/build_datasets.py
python src/train_and_evaluate.py
```

### 4. Fine-Tune Ultralytics YOLOv8 (Optional, when `yolov8n.pt` or internet is available)
```powershell
python train_yolov8.py --weights yolov8n.pt --epochs 50 --imgsz 640
```
