"""Benchmark two visible NVIDIA GPUs. See AGENTS.md for the container command."""

import argparse
import cProfile
import csv
import itertools
import pstats
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import av

from timelapse import pipeline, worker
from timelapse.pipeline import DEFAULT_JOBS, Settings, make_plan, run_plan
from timelapse.size import Size


def profile_chunk(job, updates):
    # Spawned workers collect their own timings. Include delayed packets from encode(None).
    with cProfile.Profile() as profile:
        result = worker.render_chunk(job, updates)
    times = [0.0, 0.0, 0.0]
    for (file, _, name), (_, _, _, cumulative, _) in pstats.Stats(profile).stats.items():
        if name == "pick" and file.endswith("worker.py"):
            times[0] += cumulative
        elif name == "__call__" and file.endswith("scale.py"):
            times[1] += cumulative
        elif "encode" in name and "VideoStream" in name:
            times[2] += cumulative
    return result.decoded, *times


def measure(plan):
    # This harness assumes the default CUDA device ordering on the two-card host.
    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,utilization.encoder,utilization.decoder",
        "--format=csv,noheader,nounits",
        "-lms",
        "250",
    ]
    with tempfile.TemporaryFile(mode="w+") as samples, subprocess.Popen(command, stdout=samples) as monitor:
        try:
            start = time.perf_counter()
            results = run_plan(plan)
            elapsed = time.perf_counter() - start
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        peaks = [[0, 0, 0], [0, 0, 0]]
        for card, *values in csv.reader(samples):
            if card in plan.devices:
                peaks[int(card)] = list(map(max, peaks[int(card)], map(int, values), strict=True))
    with av.open(str(plan.output)) as video:
        assert video.streams.video[0].frames == plan.frames
    totals = [sum(column) for column in zip(*results, strict=True)]
    return (elapsed, plan.frames / elapsed, plan.output.stat().st_size / 2**20, *totals, *peaks[0], *peaks[1])


def cases(suite):
    if suite == "single":
        yield "0", DEFAULT_JOBS["nvidia"], "keyframes", 1080, "hevc"
    elif suite == "scaling":
        for cards in ("0", "01"):
            yield cards, 1, "keyframes", 1080, "hevc"
        for jobs in (2, 3, 4):
            yield "01", jobs, "keyframes", 1080, "hevc"
    elif suite == "full":
        yield from itertools.product(
            ("0", "1", "01"), range(1, 5), ("keyframes", "exact"), (1080, 2160), ("hevc", "h264")
        )
    else:
        for cards in ("0", "1", "01"):
            yield cards, 1, "keyframes", 1080, "hevc"
        for jobs in (2, 3, 4):
            yield "01", jobs, "keyframes", 1080, "hevc"
        yield "01", 1, "keyframes", 2160, "hevc"
        yield "01", 1, "exact", 1080, "hevc"
        yield "01", 1, "keyframes", 1080, "h264"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--suite", choices=("short", "scaling", "single", "full"), default="short")
    args = parser.parse_args()
    pipeline.render_chunk = profile_chunk
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "devices jobs_per_gpu mode height codec frames seconds fps MiB decoded pick_s scale_s encode_s "
        "gpu0_MiB gpu0_enc_pct gpu0_dec_pct gpu1_MiB gpu1_enc_pct gpu1_dec_pct".split()
    )
    with tempfile.TemporaryDirectory() as folder:
        for cards, jobs, mode, height, codec in cases(args.suite):
            settings = Settings(
                backend="nvidia",
                jobs_per_gpu=jobs,
                mode=mode,
                codec=codec,
                scale=Size(-1, height),
                end=3600 if args.suite == "short" else None,
            )
            plan = make_plan(args.source, Path(folder) / "out.mp4", settings, list(cards))
            run_plan(plan)  # warm-up
            measurements = [measure(plan) for _ in range(3)]
            median = [round(statistics.median(col), 3) for col in zip(*measurements, strict=True)]
            writer.writerow(["+".join(cards), jobs, mode, height, codec, plan.frames, *median])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
