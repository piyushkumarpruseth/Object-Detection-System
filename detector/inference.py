from config import settings


def detect_objects(model, frame, device, confidence=None):
    results = model.predict(
        source=frame,
        conf=settings.confidence_threshold if confidence is None else confidence,
        device=device,
        verbose=False,
    )
    return results[0]
