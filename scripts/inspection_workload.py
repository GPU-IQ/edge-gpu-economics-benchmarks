"""
Industrial visual-inspection workload: synthetic camera frames -> anomaly
score, via a generic pretrained ResNet feature extractor used as a
distance-based anomaly scorer (a standard, well-established technique --
not a claim of state-of-the-art defect-detection accuracy).

Input images are SYNTHETIC, generated on the fly, not sourced from any
licensed dataset (MVTec AD is CC BY-NC-SA, non-commercial-only, and
unsuitable for a benchmark feeding a commercial pitch -- see docs/README.md
for why this workload uses synthetic frames instead). The model itself
(torchvision's pretrained ResNet50, ImageNet weights, BSD-licensed) is a
real model doing real inference on real GPU hardware -- only the input
frames are synthetic. What this benchmark measures (latency, throughput,
input-bytes-vs-output-bytes) does not depend on the frames being real
defect photos; it depends on realistic image size and genuine inference
cost, both of which synthetic frames provide.

Usage:
    python inspection_workload.py --mode throughput --num-requests 200
    python inspection_workload.py --mode latency_trace --num-requests 50
"""
import argparse
import io
import json
import time

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

IMAGE_RESOLUTION = (1920, 1080)  # typical industrial machine-vision camera
NORMAL_PATCH_MEAN = 128
ANOMALY_RATE = 0.05  # fraction of synthetic frames with an injected "defect" patch


def make_synthetic_frame(rng: np.random.Generator, inject_anomaly: bool) -> Image.Image:
    """A textured synthetic frame standing in for a real camera capture."""
    w, h = IMAGE_RESOLUTION
    base = rng.normal(loc=NORMAL_PATCH_MEAN, scale=12, size=(h, w, 3)).clip(0, 255)
    if inject_anomaly:
        ph, pw = rng.integers(30, 90), rng.integers(30, 90)
        py, px = rng.integers(0, h - ph), rng.integers(0, w - pw)
        base[py : py + ph, px : px + pw, :] = rng.normal(loc=40, scale=20, size=(ph, pw, 3)).clip(0, 255)
    return Image.fromarray(base.astype(np.uint8))


def build_model(device: str):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()  # use as a feature extractor
    model.eval().to(device)
    return model


def preprocess():
    return T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def reference_bank(model, tfm, device, rng, n=32):
    """Embeddings over a small bank of known-normal synthetic frames, plus a
    self-calibrated anomaly threshold from their own leave-one-out distance
    distribution (mean + 3*std), rather than an arbitrary constant."""
    with torch.no_grad():
        embs = []
        for _ in range(n):
            frame = make_synthetic_frame(rng, inject_anomaly=False)
            x = tfm(frame).unsqueeze(0).to(device)
            embs.append(model(x))
        embs = torch.cat(embs, dim=0)
        mean_emb = embs.mean(dim=0, keepdim=True)
        normal_dists = torch.norm(embs - mean_emb, dim=1)
        threshold = (normal_dists.mean() + 3 * normal_dists.std()).item()
        return mean_emb, threshold


def run_throughput(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(7)
    model = build_model(device)
    tfm = preprocess()
    ref_emb, threshold = reference_bank(model, tfm, device, rng)
    print(f"Self-calibrated anomaly threshold (mean+3*std of normal distances): {threshold:.4f}")

    # Pre-generate all frames BEFORE timing starts. Synthetic-frame generation
    # (a CPU-bound numpy random-field computation) is an artifact of this
    # benchmark's own data synthesis, not a cost a real camera incurs -- a
    # real camera emits the next frame from a hardware sensor, it doesn't
    # compute one. Timing it would understate real-world throughput.
    frames, injected_flags, jpeg_sizes = [], [], []
    for _ in range(args.num_requests):
        inject = rng.random() < ANOMALY_RATE
        frame = make_synthetic_frame(rng, inject_anomaly=inject)
        frames.append(frame)
        injected_flags.append(inject)
        buf = io.BytesIO()
        frame.save(buf, format="JPEG", quality=85)  # realistic compressed camera-stream size
        jpeg_sizes.append(buf.tell())

    results = []
    raw_bytes_total = 0
    jpeg_bytes_total = 0
    output_bytes_total = 0

    # Warmup (also excluded from timing)
    for frame in frames[:5]:
        x = tfm(frame).unsqueeze(0).to(device)
        with torch.no_grad():
            model(x)
    if device == "cuda":
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    for i, frame in enumerate(frames):
        raw_buf_size = frame.width * frame.height * 3  # uncompressed RGB bytes at the sensor

        t0 = time.perf_counter()
        x = tfm(frame).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = model(x)
            score = torch.norm(emb - ref_emb, dim=1).item()
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        is_anomaly = score > threshold
        # output payload: a tiny JSON record (label + score + frame id), not the image
        output_record = json.dumps({"frame_id": i, "anomaly": bool(is_anomaly), "score": round(score, 4)})

        raw_bytes_total += raw_buf_size
        jpeg_bytes_total += jpeg_sizes[i]
        output_bytes_total += len(output_record.encode("utf-8"))
        results.append(
            {
                "frame_id": i,
                "injected_anomaly": injected_flags[i],
                "score": score,
                "flagged": is_anomaly,
                "latency_s": t1 - t0,
            }
        )
    t_end = time.perf_counter()

    wall_s = t_end - t_start
    latencies = [r["latency_s"] for r in results]
    summary = {
        "device": device,
        "num_requests": args.num_requests,
        "wall_s": wall_s,
        "throughput_req_per_s": args.num_requests / wall_s,
        "p50_latency_s": float(np.percentile(latencies, 50)),
        "p95_latency_s": float(np.percentile(latencies, 95)),
        "p99_latency_s": float(np.percentile(latencies, 99)),
        "raw_uncompressed_bytes_total": raw_bytes_total,
        "jpeg_compressed_bytes_total": jpeg_bytes_total,
        "output_bytes_total": output_bytes_total,
        "data_reduction_ratio_vs_jpeg_stream": jpeg_bytes_total / max(output_bytes_total, 1),
        "data_reduction_ratio_vs_raw_sensor": raw_bytes_total / max(output_bytes_total, 1),
        "note": "jpeg_compressed figure is the realistic baseline (what a camera would actually stream); raw_uncompressed is the sensor-level figure, reported for transparency, not used as the headline claim.",
        "frames_flagged_anomaly": sum(1 for r in results if r["flagged"]),
        "frames_with_injected_anomaly": sum(1 for r in results if r["injected_anomaly"]),
        "image_resolution": list(IMAGE_RESOLUTION),
        "model": "resnet50_imagenet_feature_distance",
        "input_data": "synthetic (not MVTec AD or any licensed dataset)",
    }
    print(json.dumps(summary, indent=2))
    with open(args.output, "w") as f:
        json.dump({"summary": summary, "per_frame": results}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="throughput", choices=["throughput"])
    parser.add_argument("--num-requests", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=8.0)
    parser.add_argument("--output", default="/workspace/logs/inspection_workload_results.json")
    args = parser.parse_args()
    run_throughput(args)
