"""
Benchmark #3 server half: a minimal HTTP inference server for the same
anomaly-scoring model as inspection_workload.py, so a real client on a
separate machine can measure real network + inference latency (not
localhost loopback).

Returns server-side processing time in the response so the client can
decompose total round-trip time into network overhead vs. server
processing, without requiring clock-synchronized machines (a true one-way
upload/download split needs NTP/PTP sync, which this WiFi/broadband-only
pass does not set up -- see docs/README.md's stated limitation).
"""
import io
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
MODEL.fc = torch.nn.Identity()
MODEL.eval().to(DEVICE)
TFM = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

import numpy as np

_rng = np.random.default_rng(7)
with torch.no_grad():
    _embs = []
    for _ in range(32):
        arr = _rng.normal(128, 12, size=(1080, 1920, 3)).clip(0, 255).astype("uint8")
        x = TFM(Image.fromarray(arr)).unsqueeze(0).to(DEVICE)
        _embs.append(MODEL(x))
    _embs = torch.cat(_embs, dim=0)
    REF_EMB = _embs.mean(dim=0, keepdim=True)
    THRESHOLD = (torch.norm(_embs - REF_EMB, dim=1).mean() + 3 * torch.norm(_embs - REF_EMB, dim=1).std()).item()
print(f"Model loaded on {DEVICE}. Self-calibrated threshold: {THRESHOLD:.4f}")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        t_recv = time.perf_counter()
        length = int(self.headers["Content-Length"])
        body = self.rfile.read(length)

        t_infer_start = time.perf_counter()
        frame = Image.open(io.BytesIO(body)).convert("RGB")
        x = TFM(frame).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            emb = MODEL(x)
            score = torch.norm(emb - REF_EMB, dim=1).item()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t_infer_end = time.perf_counter()

        response = {
            "anomaly": score > THRESHOLD,
            "score": round(score, 4),
            "server_processing_ms": round((t_infer_end - t_infer_start) * 1000, 3),
            "server_total_handling_ms": round((t_infer_end - t_recv) * 1000, 3),
        }
        payload = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        pass  # quiet


if __name__ == "__main__":
    import sys

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Listening on 0.0.0.0:{port}")
    server.serve_forever()
