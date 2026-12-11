import socket
import time
import json
import statistics

def tcp_connect_rtt_ms(host, port, n=30, timeout=5):
    samples = []
    for _ in range(n):
        start = time.perf_counter()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect((host, port))
            elapsed = (time.perf_counter() - start) * 1000
            samples.append(elapsed)
        finally:
            s.close()
    return samples

def percentile(data, p):
    data = sorted(data)
    k = (len(data) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(data) - 1)
    if f == c:
        return data[f]
    return data[f] + (data[c] - data[f]) * (k - f)

targets = {
    "same_metro_charter_bench": {"host": "76.167.24.163", "port": 2020},
    "cross_country_aws_us_east_1": {"host": "98.88.15.35", "port": 443},
}

results = {}
for name, t in targets.items():
    samples = tcp_connect_rtt_ms(t["host"], t["port"], n=30)
    results[name] = {
        "host": t["host"],
        "port": t["port"],
        "n": len(samples),
        "samples_ms": [round(s, 3) for s in samples],
        "min_ms": round(min(samples), 3),
        "p50_ms": round(percentile(samples, 50), 3),
        "p95_ms": round(percentile(samples, 95), 3),
        "max_ms": round(max(samples), 3),
    }
    print(name, results[name]["min_ms"], results[name]["p50_ms"], results[name]["p95_ms"], results[name]["max_ms"])

with open("raw_tcp_connect_results.json", "w") as f:
    json.dump(results, f, indent=2)
