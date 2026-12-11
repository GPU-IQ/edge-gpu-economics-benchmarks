"""
Benchmark #3 client half: runs on a SEPARATE machine from the GPU server
(this machine, over a real network path -- see docs/README.md for exactly
what path was used and its limitations), sends synthetic camera frames,
and measures real round-trip latency, decomposed into network overhead vs.
server-reported processing time.

NOT a true one-way upload/download split -- that needs NTP/PTP clock sync
between client and server, which this WiFi/broadband-only pass does not
set up. What IS real: genuine round-trip time over a real network link,
and a real server-measured processing time subtracted out of it.
"""
import argparse
import io
import json
import time
import urllib.request

import numpy as np
from PIL import Image


def make_frame(rng, w=1920, h=1080):
    arr = rng.normal(128, 12, size=(h, w, 3)).clip(0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def run(url: str, num_requests: int, output: str):
    rng = np.random.default_rng(11)
    results = []
    for i in range(num_requests):
        payload = make_frame(rng)
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "image/jpeg"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read())
        t1 = time.perf_counter()
        rtt_ms = (t1 - t0) * 1000
        server_ms = body["server_processing_ms"]
        network_overhead_ms = rtt_ms - server_ms
        results.append(
            {
                "request_id": i,
                "rtt_ms": round(rtt_ms, 3),
                "server_processing_ms": server_ms,
                "estimated_network_overhead_ms": round(network_overhead_ms, 3),
                "payload_bytes": len(payload),
            }
        )

    rtts = [r["rtt_ms"] for r in results]
    net = [r["estimated_network_overhead_ms"] for r in results]
    summary = {
        "num_requests": num_requests,
        "url": url,
        "p50_rtt_ms": float(np.percentile(rtts, 50)),
        "p95_rtt_ms": float(np.percentile(rtts, 95)),
        "p99_rtt_ms": float(np.percentile(rtts, 99)),
        "p50_network_overhead_ms": float(np.percentile(net, 50)),
        "p95_network_overhead_ms": float(np.percentile(net, 95)),
        "note": (
            "network_overhead is RTT minus server-reported processing time, "
            "not a true one-way upload/download split (that needs clock-"
            "synced client/server, not set up here). RTT includes whatever "
            "transport the --url path actually uses -- record that path "
            "explicitly alongside these numbers, since an SSH tunnel adds "
            "protocol overhead a raw HTTP deployment would not have."
        ),
    }
    print(json.dumps({"summary": summary}, indent=2))
    with open(output, "w") as f:
        json.dump({"summary": summary, "per_request": results}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--output", default="latency_profile_results.json")
    args = parser.parse_args()
    run(args.url, args.num_requests, args.output)
