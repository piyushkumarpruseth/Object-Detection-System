def track_objects(model, source, device, confidence=0.25, tracker="bytetrack.yaml"):
    """
    Run Ultralytics tracking on an image/video/webcam source.
    Track IDs are temporary tracker identifiers, not real-world identities.
    """
    return model.track(
        source=source,
        conf=confidence,
        device=device,
        tracker=tracker,
        persist=True,
        verbose=False,
    )
