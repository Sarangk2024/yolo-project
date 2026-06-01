import argparse

import cv2
from ultralytics import YOLO


DEFAULT_MODEL_PATH = "yolov8n.pt"
DEFAULT_OUTPUT_PATH = "output.jpg"
DEFAULT_SOURCE = "https://ultralytics.com/images/bus.jpg"


def load_model(model_path: str = DEFAULT_MODEL_PATH) -> YOLO:
    return YOLO(model_path)


def detect_image(model: YOLO, image_source, output_path: str = DEFAULT_OUTPUT_PATH):
    results = model(image_source, verbose=False)
    annotated_frame = results[0].plot()

    if output_path:
        cv2.imwrite(output_path, annotated_frame)

    return annotated_frame, results[0]


def run_webcam(model: YOLO) -> None:
    capture = cv2.VideoCapture(0)

    while True:
        ret, frame = capture.read()
        if not ret:
            break

        annotated_frame, _ = detect_image(model, frame, output_path=None)
        cv2.imshow("YOLOv8 Live Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 object detection.")
    parser.add_argument(
        "--source",
        default=DEFAULT_SOURCE,
        help="Image path, URL, or video source to detect objects in.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Path where the annotated image will be saved.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Use the webcam for live detection instead of a single image.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model()

    if args.webcam:
        run_webcam(model)
        return

    detect_image(model, args.source, args.output)
    print(f"Saved annotated detection result to {args.output}")


if __name__ == "__main__":
    main()