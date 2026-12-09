# Pothole detection with YOLOv8

Train a YOLOv8m detector and use it to mark potholes in images and videos.

## Windows setup

Open PowerShell in the project folder. The project was checked with Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Training

The dataset is the [Roboflow Pothole dataset, version 1](https://universe.roboflow.com/brad-dwyer/pothole-voxrl/dataset/1), listed in `data.yaml` under ODbL v1.0. For a fresh clone, export it in YOLO format and place its `train`, `valid`, and `test` folders beside `data.yaml`. Each split needs `images` and `labels` subfolders.

```powershell
.\.venv\Scripts\python.exe training.py
```

Training saves `weights/best.pt` inside the run directory printed by Ultralytics, under `runs/detect/`. The script uses a local `yolov8m.pt` if present. Otherwise, Ultralytics downloads those starting weights. Use `--device cpu --batch 4 --workers 0` for a smaller CPU batch, or `--device 0` with a CUDA-enabled PyTorch installation to select the first NVIDIA GPU.

## Prediction

```powershell
.\.venv\Scripts\python.exe predictor.py "test\images\YOUR_IMAGE.jpg"
.\.venv\Scripts\python.exe predictor.py "C:\path\to\road.mp4" --weights "C:\path\to\best.pt"
```

Replace the example paths with your own. The default checkpoint is `runs/detect/pothole_yolov8m/weights/best.pt`. Use `--weights` to select a checkpoint from a later run or another location. Annotated files are saved under `results/`.

Git tracks the project code and configuration. Dataset folders, model checkpoints, input media in `new_media/`, and generated outputs are kept locally.
