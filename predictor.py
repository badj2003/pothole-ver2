import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "pothole_yolov8m" / "weights" / "best.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def main():
    parser = argparse.ArgumentParser(description="Detect potholes in an image or video.")
    parser.add_argument("source", type=Path, help="Path to an image or video.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    if not args.source.is_file():
        parser.error(f"Input file does not exist: {args.source}")
    extension = args.source.suffix.lower()
    if extension not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
        parser.error("Supported formats are JPG, JPEG, PNG, MP4, AVI, MOV, and MKV.")
    if not args.weights.is_file():
        parser.error(f"Weights file does not exist: {args.weights}. Train a model or pass --weights.")

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()))
    predictions = model.predict(
        source=str(args.source.resolve()),
        conf=0.25,
        save=True,
        project=str(ROOT / "results"),
        name="image_result" if extension in IMAGE_EXTENSIONS else "video_result",
        stream=True,
    )
    output_folder = None
    for prediction in predictions:
        output_folder = prediction.save_dir
    if output_folder is None:
        parser.exit(1, "No frames were processed.\n")
    print(f"Output saved in {output_folder}")


if __name__ == "__main__":
    main()
