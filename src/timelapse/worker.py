"""Render one chunk using the selected backend, writing a timestamped MP4 segment."""

from __future__ import annotations

import io
import time
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Protocol

import av
from av.video.frame import PictureType

from timelapse.backend import Backend, decoder_context
from timelapse.sampling import Chunk, prefer_earlier
from timelapse.size import Size


class ProgressSink(Protocol):
    def put(self, item: tuple[int, int | str]) -> None: ...


@dataclass(frozen=True)
class ChunkJob:
    chunk: Chunk
    device: str
    source: Path
    segment: Path
    fps: Fraction
    size: Size
    backend: Backend
    quality: int
    keyframes_only: bool
    # In exact mode, decode forward instead of seeking when the next sample is
    # at most this many seconds past the last decoded frame.
    seek_ahead: float


@dataclass(frozen=True)
class ChunkResult:
    index: int
    frames: int
    decoded: int
    seconds: float
    warning: str | None = None


class DrmError(RuntimeError):
    """Only a failure in the Pi decoder can trigger software fallback."""


class Decoder:
    """Decodes a stream, without the reinitialization a flush causes.

    container.seek() flushes the stream's own decoder, and after a flush FFmpeg
    8.0's H.264 decoder rebuilt its hwaccel, with a new pool of GPU frames. At 4K
    that cost about 4.5 ms per seek. (FFmpeg 8.1 keeps the pool.) Seeks don't
    touch this decoder, so it's flushed only when it has to be: after draining,
    or before going back to a packet it has already decoded.
    """

    def __init__(self, stream, device: str, decoder: str = "vaapi", *, separate_context: bool = False):
        self.cuda = decoder == "cuda"
        self.drm = decoder == "drm"
        try:
            self.context = decoder_context(stream, device, decoder, separate_context=separate_context)
        except (av.FFmpegError, RuntimeError, ValueError) as exc:
            if self.drm:
                raise DrmError(str(exc)) from exc
            raise
        self.flushes = 0
        self._start: int | None = None  # pts of the first packet since the last seek
        self._last: int | None = None  # highest pts decoded since the last flush
        self._drained = False

    def seek(self) -> None:
        """Call after seeking the container: the next packet starts a new run of frames."""
        self._start = None

    def missing_frame(self, t: float) -> RuntimeError:
        # Retry only if the decoder actually received packets after the seek.
        error = DrmError if self.drm and self._start is not None else RuntimeError
        return error(f"no frame decoded near {t:.3f}s")

    def decode(self, packet: av.Packet | None) -> list[av.VideoFrame]:
        """Frames from `packet`; None, or the empty packet that ends a demux, drains the decoder."""
        if packet is None or packet.pts is None:
            self._drained = True
        else:
            if self._start is None:
                if self._drained or (self._last is not None and packet.pts <= self._last):
                    self.context.flush_buffers()
                    self.flushes += 1
                    self._drained, self._last = False, None
                self._start = packet.pts
            self._last = packet.pts if self._last is None else max(self._last, packet.pts)
        try:
            frames = self.context.decode(packet)
        except (av.FFmpegError, RuntimeError) as exc:
            if self.drm:
                raise DrmError(str(exc)) from exc
            raise
        if self.cuda and any(f.format.name != "cuda" for f in frames):
            raise RuntimeError("NVDEC returned a software frame, check CUDA decoder support")
        # Frames still held for reordering from before a seek. Seeks that don't
        # flush go forward, so all of them come before the new run.
        return [f for f in frames if self._start is None or f.pts >= self._start]


class FramePicker:
    """Returns the frame nearest each requested source time; times must increase."""

    def __init__(self, container, stream, decoder: Decoder, *, keyframes_only: bool, seek_ahead: float):
        self.container = container
        self.stream = stream
        self.decoder = decoder
        self.keyframes_only = keyframes_only
        self.seek_ahead = seek_ahead
        self.decoded = 0
        self._frames: Iterator[av.VideoFrame] | None = None
        self._last: av.VideoFrame | None = None  # last frame pulled from _frames

    def pick(self, t: float) -> av.VideoFrame:
        return self._nearest_keyframe(t) if self.keyframes_only else self._nearest_frame(t)

    def _seek(self, t: float) -> None:
        self.container.seek(max(0, int(t / self.stream.time_base)), stream=self.stream, backward=True)
        self.decoder.seek()

    def _time(self, pts: int) -> float:
        return float(pts * self.stream.time_base)

    def _nearest_keyframe(self, t: float) -> av.VideoFrame:
        # The seek lands on the keyframe at or before t. Demux (without decoding)
        # up to the next keyframe, then decode only whichever of the two is closer.
        self._seek(t)
        before = after = None
        for packet in self.container.demux(self.stream):
            if packet.pts is None:  # end of stream
                break
            if not packet.is_keyframe:
                continue
            if self._time(packet.pts) <= t:
                before = packet
            else:
                after = packet
                break
        chosen = (
            before
            if prefer_earlier(t, before and self._time(before.pts), after and self._time(after.pts))
            else after
        )
        if chosen is None:
            raise RuntimeError(f"no keyframe found near {t:.3f}s")
        # Streams with B-frames hold the keyframe back for reordering. Draining
        # returns it, at the cost of a flush before the next pick.
        frames = self.decoder.decode(chosen) or self.decoder.decode(None)
        self.decoded += 1
        if not frames:
            raise self.decoder.missing_frame(t)
        return frames[0]

    def _decode_from(self, t: float) -> Iterator[av.VideoFrame]:
        self._seek(t)
        for packet in self.container.demux(self.stream):  # the final empty packet drains the decoder
            for frame in self.decoder.decode(packet):
                self.decoded += 1
                yield frame

    def _nearest_frame(self, t: float) -> av.VideoFrame:
        last = self._last
        if self._frames is None or last is None or t < last.time or t - last.time > self.seek_ahead:
            self._frames, self._last = self._decode_from(t), None
        before = self._last
        if before is not None and before.time >= t:
            return before  # sampling faster than the source frame rate repeats frames
        for frame in self._frames:
            if frame.time >= t:
                self._last = frame
                return before if prefer_earlier(t, before and before.time, frame.time) else frame
            before = frame
        self._frames = None
        if before is None:
            raise self.decoder.missing_frame(t)
        return before


def check_nvidia(
    device: str,
    jobs: int,
    source: Path,
    backend: Backend,
    size: Size,
    fps: Fraction,
    quality: int,
    active: ExitStack,
) -> str | None:
    """Exercise the requested CUDA path, keeping concurrent sessions alive on this card."""
    if not av.__version__.startswith("18.1.") or backend.encoder not in av.codecs_available:
        return f"NVIDIA needs PyAV 18.1 with {backend.encoder}, use the NVIDIA container"
    try:
        with av.open(str(source)) as video:
            stream = video.streams.video[0]
            scaling = size != Size(stream.width, stream.height)
            if scaling and "scale_cuda" not in av.filter.filters_available:
                return "PyAV lacks scale_cuda, use the NVIDIA container"
            sessions = []
            for slot in range(jobs):
                decoder = Decoder(stream, device, "cuda", separate_context=slot > 0)
                picker = FramePicker(video, stream, decoder, keyframes_only=True, seek_ahead=0)
                frame = picker.pick(float((stream.start_time or 0) * stream.time_base))
                scaler = backend.scaler(size) if scaling else None
                if scaler:
                    frame = scaler(frame)
                segment = active.enter_context(av.open(io.BytesIO(), "w", format="mp4"))
                encoder = backend.create_encoder(segment, device, fps, quality)
                encoder.width, encoder.height = size.width, size.height
                frame.pts, frame.time_base = 0, 1 / fps
                frame.pict_type = PictureType.NONE
                segment.mux(encoder.encode(frame))
                sessions.append((decoder, scaler, encoder, segment))
            for _, _, encoder, segment in sessions:
                segment.mux(encoder.encode(None))
            # NVENC session quotas can span cards. Keep these codecs alive
            # until the last device has also opened its allotted sessions.
            active.callback(sessions.clear)
    except (av.FFmpegError, RuntimeError, ValueError, MemoryError) as exc:
        return f"{exc}. Check GPU memory, video driver access and --jobs-per-gpu"
    return None


def render_chunk(job: ChunkJob, progress: ProgressSink | None = None) -> ChunkResult:
    try:
        return _render_chunk(job, progress)
    except DrmError as exc:
        if not job.backend.allow_fallback:
            raise RuntimeError(
                f"Pi HEVC decoding failed ({exc}). Check device access or omit --require-hardware"
            ) from exc
        warning = f"Pi HEVC decoding failed ({exc}). Retrying chunk {job.chunk.index} with software decoding"
    if progress is not None:
        progress.put((job.chunk.index, warning))
    # Restart the whole segment so the encoder and the sample grid both start at frame zero.
    backend = replace(job.backend, decoder="software", allow_fallback=False)
    return replace(_render_chunk(replace(job, backend=backend), progress), warning=warning)


def _render_chunk(job: ChunkJob, progress: ProgressSink | None) -> ChunkResult:
    started = time.perf_counter()
    with (
        av.open(str(job.source)) as source,
        av.open(str(job.segment), "w", format="mp4") as segment,
    ):
        stream = source.streams.video[0]
        encoder = job.backend.create_encoder(segment, job.device, job.fps, job.quality)
        source_size = Size(stream.codec_context.width, stream.codec_context.height)
        scaler = job.backend.scaler(job.size) if job.size != source_size else None
        encoder.width, encoder.height = job.size.width, job.size.height
        encoder.codec_context.gop_size = max(1, round(2 * job.fps))
        frame_time = 1 / job.fps
        encoder.time_base = frame_time

        written, last_dts = 0, None

        def write(packets: list[av.Packet]) -> None:
            nonlocal written, last_dts
            for packet in packets:
                pts, dts = packet.pts, packet.dts
                if pts is None or dts is None or pts < dts or (last_dts is not None and dts <= last_dts):
                    raise RuntimeError(f"encoder produced invalid timestamps (pts={pts}, dts={dts})")
                last_dts = dts
                segment.mux(packet)
                written += 1

        picker = FramePicker(
            source,
            stream,
            Decoder(stream, job.device, job.backend.decoder),
            keyframes_only=job.keyframes_only,
            seek_ahead=job.seek_ahead,
        )
        for n, t in enumerate(job.chunk.targets):
            frame = picker.pick(t)
            if scaler is not None:
                frame = scaler(frame)
            # Exact mode keeps the last decoded frame for the next comparison.
            # Without a scaler the encoder gets that very frame, so restore its source clock.
            if not job.keyframes_only and scaler is None:
                source_pts, source_base = frame.pts, frame.time_base
            frame.pts, frame.time_base, frame.duration = n, frame_time, 1
            # Decoded keyframes keep pict_type I, which encoders treat as a forced
            # keyframe; left alone, every output frame would be an IDR frame.
            frame.pict_type = PictureType.NONE
            write(encoder.encode(frame))
            if not job.keyframes_only and scaler is None:
                frame.pts, frame.time_base = source_pts, source_base
            if progress is not None:
                progress.put((job.chunk.index, n + 1))
        write(encoder.encode(None))
        if written != job.chunk.frames:
            raise RuntimeError(f"encoded {written} frames, expected {job.chunk.frames}")

    return ChunkResult(job.chunk.index, job.chunk.frames, picker.decoded, time.perf_counter() - started)
