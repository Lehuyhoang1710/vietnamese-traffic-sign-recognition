import argparse
import time
from collections import Counter
from pathlib import Path
import cv2
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time Vietnamese Traffic Sign Detection & Recognition (YOLOv11)"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/best_yolov11.pt",
        help="Path to trained YOLOv11 model weights (.pt)",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to image, directory of images, video file, or webcam index (e.g., '0')",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detection (default: 0.25)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.50,
        help="NMS IoU threshold (default: 0.50)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution (default: 640)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="runs/detect",
        help="Directory to save annotated outputs",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display real-time OpenCV visualization window",
    )
    return parser.parse_args()


def summarize_detections(result, class_names: dict) -> Counter:
    counts = Counter()
    if result.boxes is not None and len(result.boxes) > 0:
        for cls_id in result.boxes.cls.tolist():
            label = class_names.get(int(cls_id), f"class_{int(cls_id)}")
            counts[label] += 1
    return counts


def process_single_image(model: YOLO, img_path: Path, save_dir: Path, args) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[WARN] Could not read image: {img_path}")
        return

    t0 = time.perf_counter()
    results = model.predict(
        img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    result = results[0]
    annotated = result.plot()
    counts = summarize_detections(result, model.names)

    out_path = save_dir / f"pred_{img_path.name}"
    cv2.imwrite(str(out_path), annotated)

    summary_str = ", ".join(f"{k}: {v}" for k, v in counts.items()) or "None"
    print(
        f"[INFO] {img_path.name} | Latency: {latency_ms:.1f} ms | "
        f"Detected: [{summary_str}] -> Saved to {out_path}"
    )

    if args.show:
        cv2.imshow("Vietnamese Traffic Sign Recognition", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_video_stream(model: YOLO, source_arg: str, save_dir: Path, args) -> None:
    source = int(source_arg) if source_arg.isdigit() else source_arg
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video/webcam source: {source_arg}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out_name = (
        "webcam_output.mp4"
        if isinstance(source, int)
        else f"pred_{Path(source_arg).name}"
    )
    out_path = save_dir / out_name
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    total_counts = Counter()
    frame_idx = 0
    print(f"[INFO] Running real-time inference on '{source_arg}'... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        t0 = time.perf_counter()
        results = model.predict(
            frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False
        )
        infer_fps = 1.0 / max(time.perf_counter() - t0, 1e-6)

        result = results[0]
        annotated = result.plot()
        frame_counts = summarize_detections(result, model.names)
        total_counts.update(frame_counts)

        # HUD overlay: FPS & current frame sign count
        hud_text = f"YOLOv11 | FPS: {infer_fps:.1f} | Signs: {sum(frame_counts.values())}"
        cv2.putText(
            annotated,
            hud_text,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
        )

        writer.write(annotated)
        if args.show:
            cv2.imshow("Vietnamese Traffic Sign Recognition", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"[INFO] Processed {frame_idx} frames -> Saved output video to: {out_path}")
    if total_counts:
        print("[SUMMARY] Detected sign occurrences across frames:")
        for sign_name, count in total_counts.most_common():
            print(f"  - {sign_name}: {count}")


def main():
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found at '{weights_path}'. "
            "Ensure 'weights/best_yolov11.pt' is present."
        )

    model = YOLO(str(weights_path))
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    source_path = Path(args.source)
    if source_path.is_dir():
        images = sorted(
            p for p in source_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise FileNotFoundError(f"No supported images found in directory: {source_path}")
        print(f"[INFO] Found {len(images)} images in '{source_path}'. Running batch inference...")
        for img_p in images:
            process_single_image(model, img_p, save_dir, args)
    elif source_path.suffix.lower() in IMAGE_EXTENSIONS:
        process_single_image(model, source_path, save_dir, args)
    else:
        process_video_stream(model, args.source, save_dir, args)


if __name__ == "__main__":
    main()