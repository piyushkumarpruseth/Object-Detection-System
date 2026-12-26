import torch
from ultralytics import YOLO

from config import settings


def load_model():
    if settings.device == "cpu":
        device = "cpu"
    elif settings.device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    else:
        # Accept values such as "0" or "1" for a selected CUDA device.
        device = int(settings.device)

    model = YOLO(settings.model_path)
    print(f"YOLO model loaded: {settings.model_path}")
    if device == "cpu":
        print("Using CPU")
    elif torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    return model, device
