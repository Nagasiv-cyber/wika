"""
Optional Deep Learning Fine-Tuning Script (Ultralytics YOLOv8): train_yolov8.py
================================================================================
Uses the exported YOLO-format annotated dataset in `data/yolo_dataset/data.yaml`
(Class 0: fire_sprinkler_flow_detector, Class 1: allen_key) to fine-tune a YOLOv8n/s
detector when internet access (for initial `yolov8n.pt` weight download) or a local
`.pt` checkpoint is available.

Usage:
    python train_yolov8.py --weights yolov8n.pt --epochs 50 --imgsz 640
"""

import os
import argparse
from ultralytics import YOLO

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_YAML = os.path.join(SCRIPT_DIR, "data", "yolo_dataset", "data.yaml")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on WIKA Flow Detector & Allen Key dataset")
    parser.add_argument("--weights", default="yolov8n.pt", help="Pretrained YOLO checkpoint (e.g., yolov8n.pt)")
    parser.add_argument("--data", default=DEFAULT_DATA_YAML, help="Path to YOLO data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    model = YOLO(args.weights)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=os.path.join(SCRIPT_DIR, "runs"),
        name="wika_yolov8_detector",
        patience=15,
        exist_ok=True,
    )
    print("YOLOv8 fine-tuning complete! Best weights saved to:", results.save_dir)


if __name__ == "__main__":
    main()
