import argparse
import time
import numpy as np
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Benchmark YOLOv11 Inference Latency & FPS")
    parser.add_argument("--weights", type=str, default="weights/best_yolov11.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    dummy_img = np.random.randint(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)

    # Warmup
    for _ in range(10):
        model.predict(dummy_img, imgsz=args.imgsz, device=device, verbose=False)

    latencies = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        model.predict(dummy_img, imgsz=args.imgsz, device=device, verbose=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies))
    std_ms = float(np.std(latencies))
    fps = 1000.0 / avg_ms

    print(f"=== Benchmark Summary ({args.weights}) ===")
    print(f"Device       : {device}")
    print(f"Resolution   : {args.imgsz}x{args.imgsz}")
    print(f"Mean Latency : {avg_ms:.2f} ± {std_ms:.2f} ms")
    print(f"Throughput   : {fps:.1f} FPS")


if __name__ == "__main__":
    main()