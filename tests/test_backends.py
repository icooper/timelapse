"""End-to-end software and Pi renders using the same sample grid as Intel."""

import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from queue import SimpleQueue

import av
import pytest
from typer.testing import CliRunner
from videos import decode_indices, make_video

from timelapse import backend, worker
from timelapse.backend import Backend, is_pi, pi_decoder
from timelapse.cli import app
from timelapse.pipeline import Settings, make_plan, run_plan
from timelapse.sampling import Chunk
from timelapse.size import Size


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    if "libx265" not in av.codecs_available and not os.getenv("TEST_RPI"):
        pytest.skip("the minimal Intel image has no software HEVC encoder")
    directory = tmp_path_factory.mktemp("clips")
    return {
        codec: make_video(directory / f"{codec}.mp4", seconds=6, codec=codec, fps=Fraction(20000, 1001))
        for codec in ("h264", "hevc")
    }


@pytest.mark.parametrize("codec", ["h264", "hevc"])
@pytest.mark.parametrize(
    "mode, expected",
    [
        ("exact", [0, 17, 34, 51, 68, 85, 102, 119]),
        ("keyframes", [0, 20, 40, 60, 60, 80, 100, 100]),
    ],
)
def test_cpu_render(clips, tmp_path, codec, mode, expected):
    source = clips["h264" if codec == "hevc" else "hevc"]
    output = tmp_path / "out.mp4"
    settings = Settings(
        backend="cpu", mode=mode, speedup=17, codec=codec, scale=Size(320, -1), jobs_per_gpu=2
    )
    plan = make_plan(source, output, settings)
    progress = []
    results = run_plan(plan, on_progress=lambda done: progress.append(done.copy()))
    assert [r.frames for r in results] == [4, 4]
    assert progress[-1] == {0: 4, 1: 4}
    assert decode_indices(output) == expected
    with av.open(str(output)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == codec
        assert (stream.width, stream.height) == (320, 180)
        assert stream.average_rate == Fraction(20000, 1001)
        if codec == "hevc":
            assert stream.codec_tag == "hvc1"
        packets = [p for p in container.demux(stream) if p.size]
        assert sorted(p.pts * p.time_base for p in packets) == [Fraction(i * 1001, 20000) for i in range(8)]
        assert all(a.dts < b.dts for a, b in zip(packets, packets[1:], strict=False))


def test_rpi_h264_fallback(clips, tmp_path):
    output = tmp_path / "out.mp4"
    result = CliRunner().invoke(
        app,
        [str(clips["h264"]), "--backend", "rpi", "--scale", "320x320", "--speedup", "20", "-o", str(output)],
    )
    assert result.exit_code == 0, result.output
    assert "software" in result.output and "⚠" in result.output
    assert "swscale" in result.output and "libx265" in result.output
    assert "changes the aspect ratio" in result.output
    assert "1 chunk" in result.output
    assert decode_indices(output) == [0, 20, 40, 60, 80, 100]


@pytest.mark.parametrize(
    "options,message",
    [
        (["--backend", "rpi", "--require-hardware"], "HEVC"),
        (["--backend", "cpu", "--require-hardware"], "software"),
        (["--backend", "rpi", "--codec", "av1"], "h264"),
        (["--backend", "cpu", "--device", "/dev/dri/test"], "--device"),
    ],
)
def test_incompatible_options(clips, options, message):
    result = CliRunner().invoke(app, [str(clips["h264"]), *options, "--dry-run"])
    assert result.exit_code != 0 and message in result.output
    assert "Traceback" not in result.output


def test_driver_discovery(tmp_path):
    compatible = tmp_path / "compatible"
    compatible.write_bytes(b"raspberrypi,5-compute-module\x00brcm,bcm2712\x00")
    assert is_pi(compatible)
    compatible.write_bytes(b"other,board\x00")
    assert not is_pi(compatible)
    assert not is_pi(tmp_path / "absent")
    for node, name in (("video1", "pispbe-input"), ("video88", "rpi-hevc-dec")):
        folder = tmp_path / node
        folder.mkdir()
        (folder / "name").write_text(name + "\n")
    assert pi_decoder(tmp_path, Path("/dev")) == Path("/dev/video88")


def test_inaccessible_decoder(clips, monkeypatch, tmp_path):
    monkeypatch.setattr(backend.nvidia, "discover", lambda: {})
    monkeypatch.setattr(backend, "discover_intel_gpus", lambda: [])
    node = tmp_path / "video77"
    monkeypatch.setattr(backend, "pi_decoder", lambda: node)
    monkeypatch.setattr(backend, "is_pi", lambda: True)
    args = [str(clips["hevc"]), "--dry-run"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0 and "software" in result.output and "video77" in result.output
    node.touch(mode=0)
    if not os.access(node, os.R_OK | os.W_OK):
        result = CliRunner().invoke(app, [*args, "--require-hardware"])
        assert result.exit_code == 1 and "permission" in result.output


@pytest.mark.rpi
@pytest.mark.parametrize(
    "mode,expected",
    [
        ("keyframes", [0, 20, 40, 60, 60, 80, 100, 100]),
        ("exact", [0, 17, 34, 51, 68, 85, 102, 119]),
    ],
)
def test_drm_render(clips, tmp_path, mode, expected):
    node = pi_decoder()
    if not os.getenv("TEST_RPI") and (not node or not node.exists()):
        pytest.skip("no Pi HEVC decoder")
    output = tmp_path / "out.mp4"
    settings = Settings(require_hardware=True, speedup=17, mode=mode, scale=Size(320, 180))
    plan = make_plan(clips["hevc"], output, settings)
    assert len(plan.chunks) == 1
    assert plan.backend.decoder == "drm"
    run_plan(plan)
    assert decode_indices(output) == expected


def test_repeated_unscaled_frames_keep_source_times(clips, tmp_path):
    output = tmp_path / "repeat.mp4"
    settings = Settings(backend="cpu", mode="exact", speedup=2, fps=Fraction(100), end=0.2)
    run_plan(make_plan(clips["hevc"], output, settings))
    assert decode_indices(output) == [0, 0, 1, 1, 2, 2, 2, 3, 3, 4]


@pytest.mark.parametrize("behavior", ["exception", "empty keyframe", "empty exact"])
def test_drm_failure_restarts_segment_unless_required(clips, monkeypatch, tmp_path, behavior):
    original = worker.decoder_context

    class FailingDecoder:
        def __init__(self, stream):
            self.context = stream.codec_context

        def decode(self, packet):
            if behavior.startswith("empty"):
                return []
            if packet and packet.pts * packet.time_base >= 2:
                raise RuntimeError("injected device failure")
            return self.context.decode(packet)

        def flush_buffers(self):
            self.context.flush_buffers()

    def decoder(stream, device, method, **kwargs):
        if method == "drm":
            return FailingDecoder(stream)
        return original(stream, device, method, **kwargs)

    monkeypatch.setattr(worker, "decoder_context", decoder)
    backend = Backend("rpi", ["rpi"], "drm", "libx264", allow_fallback=True)
    job = worker.ChunkJob(
        Chunk(0, (0.0, 1.0, 2.0, 3.0)),
        "rpi",
        clips["hevc"],
        tmp_path / "segment.mp4",
        Fraction(20),
        Size(320, 180),
        backend,
        20,
        behavior != "empty exact",
        2.0,
    )
    updates = SimpleQueue()
    result = worker.render_chunk(job, updates)
    if behavior == "exception":
        assert updates.get_nowait() == (0, 1)
        assert updates.get_nowait() == (0, 2)
        assert "device failure" in result.warning
    assert updates.get_nowait() == (0, result.warning)
    assert updates.get_nowait() == (0, 1)
    assert "software" in result.warning
    assert decode_indices(job.segment) == [0, 20, 40, 60]
    with pytest.raises(RuntimeError, match="require-hardware"):
        worker.render_chunk(replace(job, backend=replace(backend, allow_fallback=False)))


def test_auto_without_hardware_warns(clips, monkeypatch):
    monkeypatch.setattr(backend.nvidia, "discover", lambda: {})
    monkeypatch.setattr(backend, "is_pi", lambda: False)
    monkeypatch.setattr(backend, "discover_intel_gpus", lambda: [])
    result = CliRunner().invoke(app, [str(clips["hevc"]), "--dry-run"])
    assert result.exit_code == 0
    assert "⚠" in result.output and "software" in result.output and "cpu backend" in result.output


def test_unsupported_chroma_falls_back_before_render(tmp_path):
    path = tmp_path / "444.mp4"
    if "libx265" not in av.codecs_available:
        pytest.skip("no software HEVC encoder")
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx265", rate=20, options={"x265-params": "log-level=error"})
        stream.width, stream.height, stream.pix_fmt = 128, 128, "yuv444p"
        frame = av.VideoFrame(128, 128, "yuv444p")
        for plane in frame.planes:
            plane.update(bytes(plane.buffer_size))
        out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    args = [str(path), "--backend", "rpi", "--dry-run"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0 and "yuv444p" in result.output and "software" in result.output
    result = CliRunner().invoke(app, [*args, "--require-hardware"])
    assert result.exit_code == 1 and "4:2:0" in result.output
