import time

import cv2


def process_video(model, input_path, output_path, device, confidence=0.25):
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise ValueError("Could not open the uploaded video.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Video metadata is invalid.")

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Could not create the output video.")

    total_frames = 0
    total_detections = 0
    started = time.perf_counter()
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            result = model.predict(
                source=frame,
                conf=confidence,
                device=device,
                verbose=False,
            )[0]
            writer.write(result.plot())
            total_frames += 1
            if result.boxes is not None:
                total_detections += len(result.boxes)
    finally:
        capture.release()
        writer.release()

    elapsed = time.perf_counter() - started
    return {
        "total_frames": total_frames,
        "total_detections": total_detections,
        "average_fps": round(total_frames / elapsed, 2) if elapsed > 0 else 0.0,
    }
