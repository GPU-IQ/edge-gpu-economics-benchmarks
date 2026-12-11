"""
Benchmark #3, corrected: a sliding scale of network latency by real
physical distance, built to fix a methodology error found after the
first pass published a single number (89ms "network overhead") that
was NOT primarily a distance measurement.

What went wrong, stated plainly: the original benchmark measured
round-trip time through an SSH local-port-forward (`ssh -L`) to reach
a GPU host without opening a public port. That tunnel's own per-request
protocol overhead (new SSH channel negotiation per connection) added
roughly 60ms on top of the real network path -- a test-harness
artifact, not a property of distance or of a real deployment's request
path. No production system serves inference traffic through an SSH
tunnel; this was a researcher's-access convenience being mistaken for
a network measurement. Caught via a direct diagnostic (raw TCP connect
timing, no tunnel) and corrected here rather than left to stand.

This script does NOT re-run the flawed test. It documents the
corrected tiers: a computed physics floor, two REAL no-tunnel
measurements at two real distances, the original SSH-tunneled figure
relabeled for what it actually was, and one explicitly MODELED
(not measured) estimate for a dedicated telco MEC backhaul link, shown
with its reasoning rather than asserted as fact.
"""
import json
import math

SPEED_OF_LIGHT_KM_S = 299792.458
FIBER_VELOCITY_FACTOR = 0.67  # typical for single-mode fiber (~2/3 c)
FIBER_SPEED_KM_S = SPEED_OF_LIGHT_KM_S * FIBER_VELOCITY_FACTOR


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def physics_floor_rtt_ms(distance_km: float, route_factor: float = 1.0) -> float:
    """Hard lower bound: straight-line fiber-speed one-way time, doubled
    for round-trip. route_factor > 1 accounts for real paths not being
    straight lines (consumer/public internet routing is rarely direct);
    1.0 is the theoretical best case."""
    one_way_s = (distance_km * route_factor) / FIBER_SPEED_KM_S
    return one_way_s * 2 * 1000


# ---- Real geolocated endpoints, measured 2026-12-11 ----
RESEARCHER_MACHINE = {"lat": 33.64086, "lon": -117.6031, "label": "Orange County, CA (approx., consumer ISP)"}
CHARTER_BENCH = {"lat": 34.05223, "lon": -118.24368, "label": "Los Angeles, CA (approx., consumer ISP, KVM VM host)"}
AWS_US_EAST_1 = {"lat": 39.0438, "lon": -77.4874, "label": "Ashburn, VA (approx., AWS us-east-1 public endpoint)"}

same_metro_km = haversine_km(
    RESEARCHER_MACHINE["lat"], RESEARCHER_MACHINE["lon"], CHARTER_BENCH["lat"], CHARTER_BENCH["lon"]
)
cross_country_km = haversine_km(
    RESEARCHER_MACHINE["lat"], RESEARCHER_MACHINE["lon"], AWS_US_EAST_1["lat"], AWS_US_EAST_1["lon"]
)

tiers = [
    {
        "tier": "physics_floor_same_metro",
        "distance_km": round(same_metro_km, 1),
        "distance_mi": round(same_metro_km * 0.621, 1),
        "method": "computed",
        "rtt_ms": round(physics_floor_rtt_ms(same_metro_km), 3),
        "note": "Straight-line fiber-speed round trip. A hard lower bound nothing can beat, not a claim about any real path.",
    },
    {
        "tier": "real_same_metro_consumer_isp",
        "distance_km": round(same_metro_km, 1),
        "distance_mi": round(same_metro_km * 0.621, 1),
        "method": "MEASURED (raw TCP connect, no tunnel, 2026-12-11)",
        "rtt_ms_range": [18, 28],
        "note": (
            "Both endpoints sit behind consumer/residential-grade ISP "
            "infrastructure (Charter Communications), not dedicated "
            "backhaul -- explains why this is ~25-45x the physics floor "
            "despite the short distance. This is the number that should "
            "have anchored the original benchmark, not the SSH-tunneled "
            "figure below."
        ),
    },
    {
        "tier": "ssh_tunneled_test_harness_artifact",
        "distance_km": round(same_metro_km, 1),
        "distance_mi": round(same_metro_km * 0.621, 1),
        "method": "MEASURED, but of the wrong thing -- see docstring",
        "rtt_ms_p50": 105.26,
        "note": (
            "This is the figure originally published as 'one-way latency "
            "profiler, WiFi/broadband only' RTT. It is NOT primarily a "
            "network-distance measurement: comparing it to the "
            "no-tunnel measurement on the same physical path above "
            "(18-28ms) shows the SSH local-port-forward itself added "
            "roughly 60-80ms of per-request protocol overhead -- channel "
            "negotiation on a fresh connection, not propagation delay. "
            "Retained here, relabeled, rather than deleted, so the "
            "correction is visible rather than quietly overwritten."
        ),
    },
    {
        "tier": "modeled_dedicated_telco_mec_backhaul",
        "distance_km": "a few miles (typical MEC siting, not this project's specific endpoints)",
        "method": "MODELED, NOT MEASURED -- shown with its reasoning, not asserted as fact",
        "rtt_ms_estimate": "~2-5",
        "note": (
            "No real dedicated (non-consumer-ISP) backhaul link was "
            "available to test directly -- a genuine gap, not papered "
            "over. This estimate is: physics floor for a few-mile "
            "straight-line distance (sub-0.1ms) plus a small fixed "
            "margin for switching/routing equipment on a short, "
            "low-hop-count dedicated path (unlike the many-hop, "
            "congestion-prone public-internet/consumer-ISP route "
            "measured above). The reasoning is shown so it can be "
            "challenged or replaced with a real measurement once one is "
            "available -- it is an engineering estimate, not a finding."
        ),
    },
    {
        "tier": "physics_floor_cross_country",
        "distance_km": round(cross_country_km, 1),
        "distance_mi": round(cross_country_km * 0.621, 1),
        "method": "computed",
        "rtt_ms": round(physics_floor_rtt_ms(cross_country_km), 3),
        "note": "Straight-line fiber-speed round trip, Southern California to Ashburn, VA.",
    },
    {
        "tier": "real_cross_country_public_internet",
        "distance_km": round(cross_country_km, 1),
        "distance_mi": round(cross_country_km * 0.621, 1),
        "method": "MEASURED (raw TCP connect, no tunnel, to a real AWS us-east-1 public endpoint, 2026-12-11)",
        "rtt_ms_range": [81, 103],
        "note": (
            "~2.2-2.8x the physics floor -- a MUCH better ratio than the "
            "same-metro consumer-ISP case, because backbone/transit "
            "routing between major internet hubs is substantially more "
            "direct and better-provisioned than last-mile residential "
            "ISP routing. This is the real number competing against any "
            "telco-edge latency claim for this specific distance class, "
            "not an inflated worst case."
        ),
    },
]

if __name__ == "__main__":
    out = {"tiers": tiers, "endpoints": {"researcher_machine": RESEARCHER_MACHINE, "charter_bench": CHARTER_BENCH, "aws_us_east_1": AWS_US_EAST_1}}
    print(json.dumps(out, indent=2))
    with open("latency_sliding_scale_results.json", "w") as f:
        json.dump(out, f, indent=2)
