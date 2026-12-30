"""Plan a time-lapse and run its chunks in parallel on the selected backend."""

from __future__ import annotations

import math
import queue
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

from timelapse.backend import Backend, select_backend
from timelapse.concat import concat_segments
from timelapse.errors import TimelapseError
from timelapse.probe import VideoInfo, keyframe_stats, probe
from timelapse.sampling import (
    Chunk,
    KeyframeStats,
    keyframes_suffice,
    plan_chunks,
    sample_interval,
    sample_times,
)
from timelapse.size import Size, scaled_size
from timelapse.worker import ChunkJob, ChunkResult, check_nvidia, render_chunk

# CQP on Intel/NVIDIA, CRF on Pi/CPU. av1_vaapi uses the 0-255 q_idx scale; 90 lands close
# to HEVC at 22 in size.
DEFAULT_QUALITY = {"hevc": 22, "h264": 20, "av1": 90}
MODES = ("auto", "keyframes", "exact")


@dataclass(frozen=True)
class Settings:
    speedup: int = 300
    fps: Fraction | None = None  # None means the input's frame rate
    scale: Size | None = None  # None keeps the input's size; -1 on one side keeps its aspect ratio
    codec: str = "hevc"
    quality: int | None = None
    jobs_per_gpu: int | None = None
    backend: str = "auto"
    require_hardware: bool = False
    mode: str = "auto"
    start: float = 0.0
    end: float | None = None


@dataclass(frozen=True)
class Plan:
    source: Path
    output: Path
    info: VideoInfo
    keyframes: KeyframeStats
    fps: Fraction
    size: Size
    step: Fraction
    keyframes_only: bool
    codec: str
    quality: int
    chunks: list[Chunk]
    backend: Backend

    @property
    def devices(self) -> list[str]:
        return self.backend.devices

    @property
    def frames(self) -> int:
        return sum(c.frames for c in self.chunks)

    def device_label(self, device: str) -> str:
        return f"GPU {device}" if self.backend.name == "nvidia" else Path(device).name

    def device_for(self, chunk: Chunk) -> str:
        return self.devices[chunk.index % len(self.devices)]


def make_plan(
    source: Path, output: Path, settings: Settings, devices: list[str] | None = None, *, dry_run: bool = False
) -> Plan:
    if settings.mode not in MODES:
        raise TimelapseError(f"unknown mode {settings.mode!r}")
    info = probe(source)
    end = info.duration if settings.end is None else min(settings.end, info.duration)
    if not 0 <= settings.start < end:
        raise TimelapseError(f"invalid range {settings.start:g}-{end:g}s (duration {info.duration:.1f}s)")
    fps = settings.fps or info.frame_rate
    source_size = Size(info.width, info.height)
    size = scaled_size(settings.scale, source_size) if settings.scale else source_size
    step = sample_interval(settings.speedup, fps)
    kf = keyframe_stats(source, info)
    if settings.mode == "auto":
        keyframes_only = keyframes_suffice(float(step), kf)
    else:
        keyframes_only = settings.mode == "keyframes"
    times = sample_times(info.start + settings.start, info.start + end, step)
    quality = settings.quality if settings.quality is not None else DEFAULT_QUALITY[settings.codec]

    def check(device: str, candidate: Backend) -> str | None:
        if not 0 <= quality <= 51:
            return None  # Validate against the selected backend before opening any codecs.
        count = min(settings.jobs_per_gpu or 1, len(times))
        return check_nvidia(device, count, source, candidate, size, fps, quality)

    backend = select_backend(
        settings.backend, devices, info, settings.codec, settings.require_hardware, None if dry_run else check
    )
    jobs = settings.jobs_per_gpu or (2 if backend.name == "intel" else 1)
    if backend.name != "intel" and not 0 <= quality <= 51:
        raise TimelapseError(f"{backend.name} encoder quality must be between 0 and 51")
    return Plan(
        source=source,
        output=output,
        info=info,
        keyframes=kf,
        fps=fps,
        size=size,
        step=step,
        keyframes_only=keyframes_only,
        codec=settings.codec,
        quality=quality,
        chunks=plan_chunks(times, len(backend.devices) * jobs),
        backend=backend,
    )


def seek_ahead(kf: KeyframeStats) -> float:
    """How far ahead exact mode decodes forward before seeking is cheaper."""
    return 2 * kf.typical if math.isfinite(kf.typical) else 10.0


def run_plan(
    plan: Plan,
    *,
    keep_temp: bool = False,
    on_progress: Callable[[dict[int, int]], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> list[ChunkResult]:
    plan.backend.check(plan.size != Size(plan.info.width, plan.info.height))
    output = plan.output.resolve()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".timelapse-", delete=not keep_temp) as tmp:
        jobs = [
            ChunkJob(
                chunk=chunk,
                device=plan.device_for(chunk),
                source=plan.source.resolve(),
                segment=Path(tmp) / f"seg_{chunk.index:03d}.mp4",
                fps=plan.fps,
                size=plan.size,
                backend=plan.backend,
                quality=plan.quality,
                keyframes_only=plan.keyframes_only,
                seek_ahead=seek_ahead(plan.keyframes),
            )
            for chunk in plan.chunks
        ]
        results = run_jobs(jobs, on_progress, on_warning)
        frames = concat_segments([job.segment for job in jobs], output, plan.fps, plan.codec)
        if frames != plan.frames:
            raise TimelapseError(f"expected {plan.frames} frames but wrote {frames}")
    return results


def run_jobs(
    jobs: list[ChunkJob],
    on_progress: Callable[[dict[int, int]], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> list[ChunkResult]:
    """Render chunks in worker processes, reporting frames done per chunk."""
    done = {job.chunk.index: 0 for job in jobs}

    def drain(updates, timeout: float) -> None:
        try:
            while True:
                index, update = updates.get(timeout=timeout)
                if isinstance(update, str):
                    done[index] = 0
                    if on_warning:
                        on_warning(update)
                else:
                    done[index] = update
                timeout = 0
        except queue.Empty:
            pass

    # CUDA contexts initialized during preflight cannot be inherited by a forked worker.
    context = get_context("spawn" if jobs[0].backend.name == "nvidia" else None)
    with context.Manager() as manager, ProcessPoolExecutor(max_workers=len(jobs), mp_context=context) as pool:
        updates = manager.Queue()
        futures = [pool.submit(render_chunk, job, updates) for job in jobs]
        while True:
            drain(updates, timeout=0.1)
            finished = [f for f in futures if f.done()]
            if on_progress:
                on_progress(done)
            failed = next((f for f in finished if f.exception()), None)
            if failed:
                for f in futures:
                    f.cancel()
                job = jobs[futures.index(failed)]
                raise TimelapseError(
                    f"chunk {job.chunk.index} on {job.device} failed: {failed.exception()}"
                ) from failed.exception()
            if len(finished) == len(futures):
                break
        drain(updates, timeout=0)
        if on_progress:
            on_progress(done)
        return [f.result() for f in futures]
