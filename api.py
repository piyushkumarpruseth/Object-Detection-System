import os
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from config import settings
from detector.inference import detect_objects
from detector.model import load_model
from processing.video import process_video

app = FastAPI(
    title=settings.app_name,
    description="YOLO-based image and video object detection API",
    version=settings.app_version,
)

# Load once when the API process starts.
model, device = load_model()


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "device": str(device),
        "model": settings.model_path,
    }


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")

    contents = await file.read(settings.max_image_size_bytes + 1)
    if len(contents) > settings.max_image_size_bytes:
        raise HTTPException(status_code=413, detail="Image exceeds the configured size limit.")

    image_array = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")

    try:
        result = detect_objects(model, image, device)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Object detection failed.") from exc

    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            detections.append({
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": round(float(box.conf[0].item()), 4),
                "bounding_box": [round(float(value), 2) for value in box.xyxy[0].tolist()],
            })

    output_dir = settings.output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.jpg"
    output_path = output_dir / filename
    if not cv2.imwrite(str(output_path), result.plot()):
        raise HTTPException(status_code=500, detail="Could not save annotated image.")

    return {
        "filename": filename,
        "total_objects": len(detections),
        "detections": detections,
        "annotated_image": f"/outputs/images/{filename}",
    }


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(status_code=415, detail="Supported video formats: MP4, AVI, MOV, MKV.")

    # Stream to disk while enforcing the upload limit.
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    input_path = settings.temp_dir / f"{uuid.uuid4().hex}{suffix}"
    total_bytes = 0
    try:
        with input_path.open("wb") as destination:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > settings.max_video_size_bytes:
                    raise HTTPException(status_code=413, detail="Video exceeds the configured size limit.")
                destination.write(chunk)

        output_name = f"{uuid.uuid4().hex}.mp4"
        output_path = settings.output_dir / output_name
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        summary = process_video(
            model=model,
            input_path=str(input_path),
            output_path=str(output_path),
            device=device,
            confidence=settings.confidence_threshold,
        )
        return {
            "filename": output_name,
            "total_frames": summary["total_frames"],
            "total_detections": summary["total_detections"],
            "average_fps": summary["average_fps"],
            "video_url": f"/outputs/{output_name}",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Video processing failed.") from exc
    finally:
        input_path.unlink(missing_ok=True)
        await file.close()


@app.get("/outputs/{filename}")
def download_video(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    path = settings.output_dir / filename
    if not path.is_file() or path.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(path, media_type="video/mp4", filename=filename)


@app.get("/outputs/images/{filename}")
def download_image(filename: str):
    if Path(filename).name != filename or Path(filename).suffix.lower() != ".jpg":
        raise HTTPException(status_code=400, detail="Invalid filename.")
    path = settings.output_dir / "images" / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path, media_type="image/jpeg", filename=filename)
