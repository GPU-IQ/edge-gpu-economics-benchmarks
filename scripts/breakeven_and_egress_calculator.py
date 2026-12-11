"""
Benchmark #1 (fleet-density utilization break-even) and #5 (data-reduction /
egress-savings), computed from REAL measured numbers where we have them, and
CURRENT researched pricing where we don't control the input. Every pricing
figure below is dated and sourced in a comment; none are invented, and where
sources disagreed, the range is recorded, not papered over with a single
falsely precise number.

Real measured inputs (from inspection_workload.py, run on one NVIDIA RTX PRO
6000 Blackwell, 2026-12-11, synthetic 1920x1080 frames through a pretrained
ResNet50 feature-distance anomaly scorer):
  - single-stream throughput: 154.13 req/s
  - data-reduction ratio vs. realistic JPEG-compressed camera stream: 10,434x

Pricing inputs (researched 2026-12-11, VERIFIED AGAINST PRIMARY SOURCES
2026-12-11 after an audit found several of these had no checkable
citation anywhere in this repo -- cloud GPU and hardware pricing is
genuinely volatile right now, see docs/README.md):
  - AWS H100 on-demand: ~$6.88/GPU-hr (p5.48xlarge $55.04/hr / 8 GPUs).
    NOT independently confirmed on AWS's own on-demand pricing page
    directly (aws.amazon.com/ec2/pricing/on-demand/ renders its rate
    table client-side, not in static HTML) -- corroborated instead by
    multiple third-party trackers (doit.com, instances.vantage.sh), all
    agreeing on $55.04/hr for this instance/region as of 2026-12-11.
    Other sources ranged $3.93-$12.30/GPU-hr depending on
    region/date/whether post-discount. Used here: $6.88, with the full
    range carried through as a sensitivity band, not discarded.
  - AWS H100 Capacity Block (reserved/prepaid): $5.970/GPU-hr for
    p5.48xlarge in US East (N. Virginia) -- CONFIRMED by direct fetch of
    AWS's own page, aws.amazon.com/ec2/capacityblocks/pricing, 2026-12-11
    ($47.757/instance-hr / 8 GPUs = $5.970/GPU-hr exactly).
  - AWS internet egress: $0.09/GB -- CONFIRMED by direct fetch of AWS's
    own page, aws.amazon.com/vpc/pricing/, 2026-12-11 (quoted directly in
    AWS's own NAT Gateway pricing example: "the Data Transfer Out to
    Internet rate set at $0.09 per GB"); first 100GB/month free.
  - AWS cross-region data transfer: ~$0.02/GB, used ONLY in the hybrid
    scenario below (two different AWS regions, not two clouds). This is a
    distinct line item from internet egress, and most published cloud TCO
    comparisons quietly omit it -- see the "Enterprise cloud egress
    discount reality" research report (2026-12-11) and docs/README.md for
    why it's included here explicitly rather than left out. NOT
    independently re-confirmed by direct fetch in this audit pass --
    carried over from the earlier research report.
  - No enterprise egress discount is applied anywhere in this script. That
    same research report found no credible, named source disclosing an
    actual negotiated commercial-enterprise egress discount percentage --
    the 20-70% figures that circulate online trace to one unverified
    content-marketing site. $0.09/GB is used as the honest list-price
    anchor throughout, not a guessed discounted rate.
  - RTX PRO 6000 Blackwell GPU hardware cost: the SERVER edition (what's
    actually racked for this kind of workload) has no confirmed public
    price as of this research pass. Using the WORKSTATION edition's
    NVIDIA Marketplace price ($13,250, per Tom's Hardware, up from an
    $8,565 launch price less than a year earlier -- a 55% increase) as a
    conservative proxy. **Flagging a real uncertainty found during this
    audit, not resolved**: a direct fetch of NVIDIA's own marketplace
    page did not load (timeout), and other 2026 reporting suggests
    NVIDIA may have raised this further to ~$16,000 since the $13,250
    figure was recorded -- not independently confirmed either way. If
    true, $13,250 UNDERSTATES current hardware cost on top of already
    being a workstation-not-server proxy; this should be re-checked
    before being relied on for a live pitch number.

Power draw, CORRECTED 2026-12-11: this previously used 450W, described
as "mid-point of this project's own nvidia-smi readings." That
description was false -- no such readings existed anywhere in this
project before this correction; it was an unverified guess dressed up
as a measurement, the same category of error as the SSH-distance
conflation in the latency benchmark. A real power capture (polling
nvidia-smi during an actual inspection_workload.py run) found: true
idle ~29W, "model loaded, idle between synchronous single-stream
requests" ~80-84W, peak during active compute ~92-105W. This script now
uses 105W (the real measured peak for THIS workload) instead of 450W.
This is a LOWER-BOUND figure specific to a lightweight, single-stream,
unbatched inference workload (a feature-distance anomaly scorer) -- a
heavier production workload (larger batch sizes, higher concurrency,
video codec/transcode stages) would plausibly draw substantially more,
and that ceiling has not been measured. Flagged as workload-specific,
not a universal GPU power constant.
"""
import argparse
import json

# ---- Real measured numbers (this project's own benchmark run) ----
MEASURED_THROUGHPUT_REQ_PER_S = 154.13
MEASURED_DATA_REDUCTION_RATIO = 10434.28  # vs. realistic JPEG stream, not raw sensor bytes
JPEG_FRAME_BYTES_AVG = 161042607 / 300  # from the 300-frame run: ~536,808 bytes/frame

# ---- Researched pricing (dated, sourced; ranges carried where sources disagreed) ----
AWS_H100_ONDEMAND_USD_PER_GPU_HR = 6.88
AWS_H100_ONDEMAND_RANGE = (3.93, 12.30)  # low/high across disagreeing sources
AWS_H100_RESERVED_CAPACITY_BLOCK_USD_PER_GPU_HR = 5.97
AWS_EGRESS_USD_PER_GB_FIRST_10TB = 0.09
AWS_CROSS_REGION_USD_PER_GB = 0.02  # used only in the hybrid-DR scenario

GPU_HARDWARE_COST_USD = 13250.0  # workstation-edition proxy, see module docstring
GPU_DEPRECIATION_YEARS = 4
GPU_SUSTAINED_POWER_W = 105  # REAL measured peak during active single-stream compute, 2026-12-11 (see module docstring correction)
ELECTRICITY_USD_PER_KWH = 0.0952  # CORRECTED 2026-12-11: CONFIRMED by direct fetch of EIA's own table (epm_table_grapher.php?t=epmt_5_6_a), U.S. total industrial average, September 2026 (preliminary) = 9.52 cents/kWh. Previously used $0.14/kWh, labeled "US industrial average, EIA, approximate" with no citation and no check against EIA's actual published figure -- a ~47% overstatement versus the real, current, government-published number.
PUE_OVERHEAD_FACTOR = 1.3  # cooling/facility overhead multiplier, typical enterprise (not hyperscaler-grade)


def edge_cost_per_hour() -> dict:
    hours_per_year = 365 * 24
    amortized_hw_per_hr = GPU_HARDWARE_COST_USD / (GPU_DEPRECIATION_YEARS * hours_per_year)
    power_kwh_per_hr = (GPU_SUSTAINED_POWER_W / 1000) * PUE_OVERHEAD_FACTOR
    power_cost_per_hr = power_kwh_per_hr * ELECTRICITY_USD_PER_KWH
    return {
        "amortized_hardware_usd_per_hr": amortized_hw_per_hr,
        "power_facility_usd_per_hr": power_cost_per_hr,
        "total_usd_per_hr": amortized_hw_per_hr + power_cost_per_hr,
    }


def breakeven_analysis():
    edge = edge_cost_per_hour()
    edge_cost_hr = edge["total_usd_per_hr"]

    results = []
    for utilization_pct in [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        util = utilization_pct / 100.0
        # Cloud: you pay only for the hours you actually use, at on-demand rate.
        cloud_cost_per_hr_of_capacity = AWS_H100_ONDEMAND_USD_PER_GPU_HR * util
        # Edge: you pay the full fixed cost regardless of utilization --
        # that's the entire point of this comparison.
        edge_cost_per_hr_of_capacity = edge_cost_hr
        results.append(
            {
                "utilization_pct": utilization_pct,
                "cloud_effective_usd_per_hr": round(cloud_cost_per_hr_of_capacity, 4),
                "edge_fixed_usd_per_hr": round(edge_cost_per_hr_of_capacity, 4),
                "edge_cheaper": edge_cost_per_hr_of_capacity < cloud_cost_per_hr_of_capacity,
            }
        )

    # Solve the crossover utilization analytically: edge_cost_hr = on_demand * util
    crossover_util_pct = round(100 * edge_cost_hr / AWS_H100_ONDEMAND_USD_PER_GPU_HR, 1)
    crossover_range = [
        round(100 * edge_cost_hr / AWS_H100_ONDEMAND_RANGE[1], 1),  # high price -> lower crossover util
        round(100 * edge_cost_hr / AWS_H100_ONDEMAND_RANGE[0], 1),  # low price -> higher crossover util
    ]

    return {
        "edge_cost_breakdown_usd_per_hr": edge,
        "aws_h100_ondemand_usd_per_hr": AWS_H100_ONDEMAND_USD_PER_GPU_HR,
        "aws_h100_ondemand_range_usd_per_hr": AWS_H100_ONDEMAND_RANGE,
        "sensitivity_table": results,
        "crossover_utilization_pct": crossover_util_pct,
        "crossover_utilization_range_pct": crossover_range,
        "interpretation": (
            f"Above ~{crossover_util_pct}% sustained utilization (range "
            f"{crossover_range[0]}-{crossover_range[1]}% depending on which "
            "on-demand price point you use), owning the GPU is cheaper than "
            "renting it on-demand. Below that, cloud rental wins. This "
            "ignores reserved/Capacity Block pricing, which narrows the gap "
            "-- see reserved_comparison for that case."
        ),
        "important_limitation": (
            f"This crossover (~{crossover_util_pct}%) is noticeably lower "
            "than the 22-80% range found in the earlier research pass's "
            "vendor TCO models (e.g. Lenovo). That's because this "
            "calculation prices ONLY the bare GPU (hardware amortization + "
            "power) -- it excludes server chassis/CPU/RAM/networking, "
            "admin and support labor, facility overhead beyond "
            "electricity, and redundancy/failover costs, all of which "
            "raise the real edge cost per hour and push the true "
            "crossover utilization higher, likely into that 22-80% range. "
            "Reported here as a deliberately narrow, GPU-only comparison "
            "-- not the full system TCO -- so it is not mistaken for a "
            "complete cost model."
        ),
        "power_draw_correction": (
            f"GPU_SUSTAINED_POWER_W is {GPU_SUSTAINED_POWER_W}W, a REAL "
            "measured peak (not an assumption) captured by polling "
            "nvidia-smi during an actual inspection_workload.py run on "
            "2026-12-11 -- true idle was ~29W, 'model loaded, idle "
            "between requests' was ~80-84W, and active single-stream "
            "compute peaked at ~92-105W. This replaced an earlier, "
            "unverified 450W figure that was described as a measurement "
            "but was not one. Using the real, lower number makes edge "
            "ownership look MORE favorable (a lower crossover "
            "utilization), which is exactly why it needed to be checked "
            "rather than assumed. This figure is workload-specific to a "
            "lightweight, unbatched, single-stream inference workload -- "
            "a heavier production workload (larger batches, higher "
            "concurrency, video codec stages) would plausibly draw "
            "meaningfully more power, and that ceiling has not been "
            "measured here."
        ),
        "reserved_comparison": {
            "aws_h100_capacity_block_usd_per_hr": AWS_H100_RESERVED_CAPACITY_BLOCK_USD_PER_GPU_HR,
            "crossover_utilization_pct_vs_reserved": round(
                100 * edge_cost_hr / AWS_H100_RESERVED_CAPACITY_BLOCK_USD_PER_GPU_HR, 1
            ),
            "note": "Reserved/Capacity Block pricing requires a multi-year commitment and no cancellation (AWS), which is itself one of the hyperscaler shortcomings this project's research found -- the lower price comes with the lock-in risk, not for free.",
        },
    }


def egress_cost_internet(gb_per_month: float) -> float:
    # single-tier approximation at the $0.09/GB rate; most sites in this
    # ICP (per-site camera volume) won't reach the next pricing tier.
    billable_gb = max(0, gb_per_month - 0.1)  # first 100GB/month free
    return billable_gb * AWS_EGRESS_USD_PER_GB_FIRST_10TB


def egress_cost_hybrid_with_dr_replica(gb_per_month: float) -> float:
    """Scenario B: edge site -> primary cloud region (internet egress,
    $0.09/GB), and the primary region also replicates the SAME data to a
    secondary region for disaster-recovery/compliance (cross-region,
    $0.02/GB), stacked on top. This is a very common real pattern --
    most enterprises with a DR posture replicate critical data
    cross-region regardless of whether it originated at the edge or was
    cloud-native to begin with. Both legs are costed on the SAME byte
    volume (whatever reaches the primary region), since replication
    forwards exactly what arrived, not a second independent copy
    generated at the edge."""
    return egress_cost_internet(gb_per_month) + gb_per_month * AWS_CROSS_REGION_USD_PER_GB


def egress_savings_analysis(frames_per_second: float, hours_per_day: float, num_sites: int):
    frames_per_day = frames_per_second * 3600 * hours_per_day
    jpeg_bytes_per_day = frames_per_day * JPEG_FRAME_BYTES_AVG
    jpeg_gb_per_day = jpeg_bytes_per_day / 1e9

    output_bytes_per_frame = 15434 / 300  # measured: total output bytes / num frames in our run
    filtered_gb_per_day = (frames_per_day * output_bytes_per_frame) / 1e9

    jpeg_gb_per_month = jpeg_gb_per_day * 30
    filtered_gb_per_month = filtered_gb_per_day * 30

    scenarios = {
        "scenario_a_edge_to_single_region": {
            "description": (
                "Telco edge site (outside any hyperscaler network) sends "
                "data to one cloud region. Pure internet egress, no "
                "replication. The simplest, most direct case."
            ),
            "if_streaming_full_jpeg_video_usd_per_month": round(egress_cost_internet(jpeg_gb_per_month), 2),
            "if_filtering_locally_first_usd_per_month": round(egress_cost_internet(filtered_gb_per_month), 2),
        },
        "scenario_b_hybrid_with_dr_replica": {
            "description": (
                "Same edge site sends data to a primary cloud region "
                "(internet egress, $0.09/GB), and that primary region "
                "also replicates the data to a secondary region for "
                "disaster-recovery/compliance (cross-region, $0.02/GB "
                "stacked on top) -- a very common enterprise pattern "
                "independent of data origin. Both legs costed on the "
                "same filtered-vs-unfiltered byte volume for a fair "
                "comparison to Scenario A."
            ),
            "if_streaming_full_jpeg_video_usd_per_month": round(
                egress_cost_hybrid_with_dr_replica(jpeg_gb_per_month), 2
            ),
            "if_filtering_locally_first_usd_per_month": round(
                egress_cost_hybrid_with_dr_replica(filtered_gb_per_month), 2
            ),
        },
    }

    per_site = {
        "frames_per_day": round(frames_per_day),
        "jpeg_gb_per_month": round(jpeg_gb_per_month, 2),
        "filtered_gb_per_month": round(filtered_gb_per_month, 6),
        "measured_data_reduction_ratio": round(MEASURED_DATA_REDUCTION_RATIO, 1),
        "scenarios": scenarios,
    }

    fleet = {
        "num_sites": num_sites,
        "scenario_a_savings_usd_per_month_full_fleet": round(
            num_sites
            * (
                scenarios["scenario_a_edge_to_single_region"]["if_streaming_full_jpeg_video_usd_per_month"]
                - scenarios["scenario_a_edge_to_single_region"]["if_filtering_locally_first_usd_per_month"]
            ),
            2,
        ),
        "scenario_b_savings_usd_per_month_full_fleet": round(
            num_sites
            * (
                scenarios["scenario_b_hybrid_with_dr_replica"]["if_streaming_full_jpeg_video_usd_per_month"]
                - scenarios["scenario_b_hybrid_with_dr_replica"]["if_filtering_locally_first_usd_per_month"]
            ),
            2,
        ),
        "note": (
            "Scenario B's dollar savings are larger in absolute terms "
            "than Scenario A's (the cross-region leg scales with the "
            "same byte-volume gap), but the PROPORTIONAL case for "
            "filtering locally is identical in both -- filtering reduces "
            "bytes before either leg ever runs, so the measured data-"
            "reduction ratio above applies to both scenarios unchanged."
        ),
    }

    return {"per_site": per_site, "fleet": fleet, "assumptions": {"frames_per_second": frames_per_second, "hours_per_day": hours_per_day}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", type=float, default=5.0, help="camera frame rate per site")
    parser.add_argument("--hours-per-day", type=float, default=16.0)
    parser.add_argument("--num-sites", type=int, default=20)
    parser.add_argument("--output", default="breakeven_and_egress_results.json")
    args = parser.parse_args()

    out = {
        "breakeven": breakeven_analysis(),
        "egress_savings": egress_savings_analysis(args.fps, args.hours_per_day, args.num_sites),
    }
    print(json.dumps(out, indent=2))
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
