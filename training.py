import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Train a YOLO pothole detector.")
    parser.add_argument("--device", help="Training device, for example cpu or 0 for the first GPU.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    for split in ("train", "valid", "test"):
        for folder in ("images", "labels"):
            directory = ROOT / split / folder
            if not directory.is_dir():
                parser.error(f"Missing dataset folder: {directory}. See README.md for setup.")

    from ultralytics import YOLO

    local_weights = ROOT / "yolov8m.pt"
    model = YOLO(str(local_weights) if local_weights.is_file() else local_weights.name)
    model.train(
        data=str(ROOT / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(ROOT / "runs" / "detect"),
        name="pothole_yolov8m",
    )


if __name__ == "__main__":
    main()
