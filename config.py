import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _positive_int(name: str, default: str) -> int:
    value = int(os.getenv(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return value


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Real-Time Object Detection API")
    app_version: str = os.getenv("APP_VERSION", "1.0.0")
    model_path: str = os.getenv("MODEL_PATH", "yolo26n.pt")
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
    device: str = os.getenv("DEVICE", "auto").lower()
    max_image_size_mb: int = _positive_int("MAX_IMAGE_SIZE_MB", "10")
    max_video_size_mb: int = _positive_int("MAX_VIDEO_SIZE_MB", "100")
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", "outputs"))
    temp_dir: Path = Path(os.getenv("TEMP_DIR", "temp"))

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def max_video_size_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024


settings = Settings()
