import argparse
import os
from pathlib import Path

from ultralytics import YOLO

#--------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train the YOLOv8 face mask detector.")
    parser.add_argument("--device", default="0", help="CUDA device index or cpu (default: 0)")
    args = parser.parse_args()

    project = Path(__file__).resolve().parent
    os.chdir(project)
    model = YOLO("yolov8m.pt")
    model.train(
        data=str(project / "data.yaml"),
        epochs=20,
        imgsz=640,
        device=args.device,
        batch=16,
        workers=0,
    )


if __name__ == "__main__":
    main()
