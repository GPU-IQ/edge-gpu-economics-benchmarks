"""
Benchmark #3, real validation of the "dedicated telco MEC backhaul"
tier -- NOT YET RUN as of 2026-12-11. This script is written ahead of
the hardware landing (a MaiaEdge PBC 124-C at the customer-premises
end, paired with a PBC 2000 at an operator point-of-presence / data
center) so the test is defined and falsifiable before the result
exists, not improvised to fit a preferred outcome afterward.

What this does and doesn't test, stated plainly: it does NOT test
"does new wire make it faster" -- the physical last-mile medium at the
customer-premises end is expected to be unchanged, since MaiaEdge's own
material describes the PBC 100 Series as running "over available
transport without new fiber builds." It DOES test whether a privately
orchestrated Layer 2 path (MaiaEdge's "SD-Ethernet") closes some or all
of the gap this project already found between real same-metro
consumer-ISP routing (18-28ms, measured, see
latency_sliding_scale.py) and that same path's own physics floor
(0.745ms). Same physical medium, same measurement method, same source
machine -- the only variable that changes is the routing path.

Usage, once the PBC pair is live:
    python latency_maiaedge_validation.py --private-host <host reachable
        through the PBC 2000 PoP> --public-host <same real endpoint
        reachable over the existing public-internet path, for a fair
        same-target comparison> --port 443
"""
import argparse
import json
import socket
import time

PUBLIC_INTERNET_BASELINE_MS = {
    "source": "latency_sliding_scale.py, tier 'real_same_metro_consumer_isp', 2026-12-11",
    "rtt_ms_range": [18, 28],
    "note": "Same physical source machine, same metro distance, standard public-internet routing. The comparison point this test exists to beat or confirm.",
}

PHYSICS_FLOOR_MS = {
    "source": "latency_sliding_scale.py, tier 'physics_floor_same_metro', 2026-12-11",
    "rtt_ms": 0.745,
    "note": "Hard lower bound for the same ~74.8km same-metro distance. Nothing beats this; it's the ceiling on how good the private-path result can possibly be.",
}


def tcp_connect_rtt_ms(host: str, port: int, n: int = 20) -> list:
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        try:
            with socket.create_connection((host, port), timeout=5):
                pass
        except OSError as e:
            raise RuntimeError(f"Could not connect to {host}:{port} -- {e}")
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1000)
    return samples


def percentile(data, p):
    data = sorted(data)
    k = (len(data) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(data) - 1)
    return data[f] + (data[c] - data[f]) * (k - f)


def summarize(samples, label):
    return {
        "label": label,
        "n": len(samples),
        "p50_ms": round(percentile(samples, 50), 3),
        "p95_ms": round(percentile(samples, 95), 3),
        "p99_ms": round(percentile(samples, 99), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-host", required=True, help="Host reachable through the PBC 2000 private Ethernet path")
    parser.add_argument("--public-host", required=True, help="Same real target reachable over the existing public-internet path, for a fair comparison")
    parser.add_argument("--port", type=int, default=443)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--output", default="latency_maiaedge_validation_results.json")
    args = parser.parse_args()

    private_samples = tcp_connect_rtt_ms(args.private_host, args.port, args.n)
    public_samples = tcp_connect_rtt_ms(args.public_host, args.port, args.n)

    private_summary = summarize(private_samples, "maiaedge_private_sd_ethernet_path")
    public_summary = summarize(public_samples, "public_internet_path_same_run")

    result = {
        "private_path_measured": private_summary,
        "public_path_measured_this_run": public_summary,
        "public_path_prior_baseline": PUBLIC_INTERNET_BASELINE_MS,
        "physics_floor": PHYSICS_FLOOR_MS,
        "interpretation": (
            f"Private path p50 was {private_summary['p50_ms']}ms vs. public "
            f"path p50 of {public_summary['p50_ms']}ms on the same run, same "
            f"source machine. Compare both to the physics floor "
            f"({PHYSICS_FLOOR_MS['rtt_ms']}ms) and the prior public-internet "
            f"baseline ({PUBLIC_INTERNET_BASELINE_MS['rtt_ms_range']}ms) to "
            "see how much of the consumer-ISP routing penalty the private "
            "path actually closes. Report this number whichever way it "
            "comes out -- this test was written to be falsifiable before "
            "the result existed, not fit to a preferred outcome after."
        ),
    }
    print(json.dumps(result, indent=2))
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
