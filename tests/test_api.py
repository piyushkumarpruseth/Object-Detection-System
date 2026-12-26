import numpy as np
import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def client():
    return TestClient(api.app)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_invalid_image(client):
    response = client.post(
        "/detect/image",
        files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
    )
    assert response.status_code == 400


def test_large_image(client, monkeypatch):
    fake_settings = type("FakeSettings", (), {"max_image_size_bytes": 5})()
    monkeypatch.setattr(api, "settings", fake_settings)
    response = client.post(
        "/detect/image",
        files={"file": ("large.jpg", b"123456", "image/jpeg")},
    )
    assert response.status_code == 413


def test_invalid_video_format(client):
    response = client.post(
        "/detect/video",
        files={"file": ("document.txt", b"not-video", "text/plain")},
    )
    assert response.status_code == 415


def test_successful_image_detection(client, monkeypatch, tmp_path):
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, encoded = __import__("cv2").imencode(".jpg", image)
    assert ok

    class FakeBox:
        cls = [type("Value", (), {"item": lambda self: 0})()]
        conf = [type("Value", (), {"item": lambda self: 0.9})()]
        xyxy = [type("Coords", (), {"tolist": lambda self: [1, 2, 20, 25]})()]

    class FakeResult:
        boxes = [FakeBox()]

        def plot(self):
            return image

    class FakeModel:
        names = {0: "person"}

    monkeypatch.setattr(api, "model", FakeModel())
    monkeypatch.setattr(api, "detect_objects", lambda *args, **kwargs: FakeResult())
    monkeypatch.setattr(api.settings, "output_dir", tmp_path)

    response = client.post(
        "/detect/image",
        files={"file": ("test.jpg", encoded.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_objects"] == 1
    assert body["detections"][0]["class_name"] == "person"
    assert (tmp_path / "images" / body["filename"]).exists()


def test_missing_video_download(client):
    response = client.get("/outputs/missing.mp4")
    assert response.status_code == 404
