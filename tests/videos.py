"""Synthetic test videos whose frames carry their own index, so tests can tell which frame was picked."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import av.codec.hwaccel
import numpy as np

WIDTH, HEIGHT = 640, 360
BASE, SPACING = 50, 4  # index = hi * BASE + lo, each painted as a flat gray level 16 + SPACING * digit


def paint(index: int) -> np.ndarray:
    """A yuv420p frame: the left half's luma encodes index % BASE, the right half index // BASE."""
    data = np.full((HEIGHT * 3 // 2, WIDTH), 128, np.uint8)
    data[:HEIGHT, : WIDTH // 2] = 16 + SPACING * (index % BASE)
    data[:HEIGHT, WIDTH // 2 :] = 16 + SPACING * (index // BASE)
    return data


def read_index(frame: av.VideoFrame) -> int:
    luma = frame.reformat(format="yuv420p").to_ndarray()[: frame.height]
    w = frame.width
    lo = round((float(luma[:, w // 8 : 3 * w // 8].mean()) - 16) / SPACING)
    hi = round((float(luma[:, 5 * w // 8 : 7 * w // 8].mean()) - 16) / SPACING)
    return hi * BASE + lo


def make_video(
    path: Path,
    *,
    seconds: float,
    codec: str = "h264",
    fps: int | Fraction = 20,
    gop: int = 20,
    bframes: bool = True,
) -> Path:
    """H.264 or HEVC with a keyframe exactly every `gop` frames.

    Some cameras use B-frames, so the decoder holds frames back for reordering.
    Others, like the ones benchmarked in the README, don't.
    """
    params = f"keyint={gop}:min-keyint={gop}:scenecut=0" + ("" if bframes else ":bframes=0")
    encoder = "libx265" if codec == "hevc" else "libx264"
    if codec == "hevc":
        params += ":open-gop=0:log-level=error"
    with av.open(str(path), "w") as out:
        stream = out.add_stream(
            encoder, rate=fps, options={"preset": "veryfast", f"{encoder[3:]}-params": params}
        )
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for i in range(round(seconds * fps)):
            frame = av.VideoFrame.from_ndarray(paint(i), format="yuv420p")
            frame.pts = i
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return path


def decode_indices(path: Path, device: str | None = None) -> list[int]:
    """Indices of every frame in `path`, decoding on `device` if given (needed for AV1 here)."""
    hwaccel = av.codec.hwaccel.HWAccel("vaapi", device) if device else None
    with av.open(str(path), hwaccel=hwaccel) as container:
        if hwaccel:
            # As in worker.Decoder: with pix_fmt preset to "vaapi", the AV1 decoder skips get_format().
            container.streams.video[0].codec_context.pix_fmt = "yuv420p"
        return [read_index(frame) for frame in container.decode(video=0)]
