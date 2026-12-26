import argparse

import cv2

from detector.inference import detect_objects
from detector.model import load_model


def main():
    parser = argparse.ArgumentParser(description="Run YOLO object detection on an image.")
    parser.add_argument("--source", default="sample_images/test.jpg", help="Path to an image.")
    parser.add_argument("--output", default="outputs/detection.jpg", help="Annotated output path.")
    args = parser.parse_args()

    model, device = load_model()
    image = cv2.imread(args.source)
    if image is None:
        raise SystemExit(f"Could not read image: {args.source}")

    result = detect_objects(model, image, device)
    output = result.plot()
    output_path = args.output
    import os
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if not cv2.imwrite(output_path, output):
        raise SystemExit("Could not write annotated image.")
    print(f"Detected {len(result.boxes) if result.boxes is not None else 0} objects.")
    print(f"Saved result to: {output_path}")


if __name__ == "__main__":
    main()
