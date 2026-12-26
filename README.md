# Real-Time Object Detection API

A YOLO-based object detection project with image/video inference, a FastAPI interface, optional GPU acceleration, and Docker support.

## Features

- Image object detection with class names, confidence scores, and bounding boxes.
- Annotated image output.
- Video processing with annotated MP4 output.
- GPU selection through PyTorch/CUDA, with CPU fallback.
- FastAPI Swagger documentation.
- Configurable settings through environment variables.
- Docker Compose configuration with NVIDIA GPU access.
- Basic API tests using pytest.

## Project structure

```text
Objectdetector/
├── detector/
│   ├── __init__.py
│   ├── model.py
│   └── inference.py
├── processing/
│   ├── __init__.py
│   ├── video.py
│   └── tracking.py
├── sample_images/
├── videos/
├── outputs/
├── temp/
├── tests/
│   ├── __init__.py
│   └── test_api.py
├── api.py
├── config.py
├── main.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
└── .dockerignore
```

## Requirements

- Python 3.11 recommended
- Windows, Linux, or macOS
- NVIDIA GPU and a compatible NVIDIA driver for GPU inference (optional)
- Docker Desktop with WSL2 GPU support for GPU inference inside Docker (optional)

## Local setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

The first run downloads the configured YOLO weights (`yolo26n.pt`) automatically if they are not present. Keep the model weights out of Git if you do not intend to distribute them.

Run image detection:

```powershell
python main.py --source sample_images/test.jpg --output outputs/detection.jpg
```

Start the API:

```powershell
uvicorn api:app --reload
```

Open http://localhost:8000/docs.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API and device status |
| POST | `/detect/image` | Upload an image for detection |
| POST | `/detect/video` | Upload and process a video |
| GET | `/outputs/{filename}` | Retrieve an annotated MP4 |
| GET | `/outputs/images/{filename}` | Retrieve an annotated JPG |

Image and video uploads are limited by the settings in `.env`.

## Docker

Make sure Docker Desktop is running. Copy `.env.example` to `.env`, then:

```powershell
docker compose config
docker compose build
docker compose up -d
docker compose ps
```

Check GPU access inside the container:

```powershell
docker compose exec object-detection-api python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

Open http://localhost:8000/docs.

Stop the container:

```powershell
docker compose down
```

## Tests

```powershell
python -m pytest tests -v
```

The API module loads the YOLO model when imported, so the first test run may download model weights if they are not already available.

## GitHub upload

1. Review `.gitignore` and make sure `.env`, `.venv`, generated outputs, and private files are not committed.
2. Do not upload API keys, passwords, or private datasets.
3. Add a few small sample images/videos only if you have permission to share them.
4. Add screenshots of the Swagger UI and sample detection output to the README if desired.
5. Commit and push:

```powershell
git init
git add .
git status
git commit -m "Initial release: YOLO object detection API"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

## Important notes

- `DEVICE=auto` selects CUDA device 0 when available and otherwise uses CPU.
- Tracking IDs are tracker-generated session IDs, not verified real-world identities.
- This is a learning/portfolio project, not a safety-critical detection system.
- For production use, add authentication, rate limiting, structured logging, stronger video validation, job queues for long videos, and deployment-specific monitoring.
