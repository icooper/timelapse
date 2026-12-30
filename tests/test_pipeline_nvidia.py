"""End-to-end NVIDIA tests run in the CUDA-enabled image."""

import os
from fractions import Fraction

import av
import pytest
from videos import decode_indices, make_video

from timelapse import nvidia
from timelapse.pipeline import Settings, make_plan, run_plan
from timelapse.size import Size
from timelapse.worker import Decoder, FramePicker

pytestmark = pytest.mark.nvidia


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    if not os.getenv("TEST_NVIDIA"):
        pytest.skip("run in test-nvidia with TEST_NVIDIA=1")
    assert nvidia.discover(), "no NVIDIA GPU visible in container"
    directory = tmp_path_factory.mktemp("nvidia")
    return {
        codec: make_video(directory / f"{codec}.mp4", seconds=6, codec=codec) for codec in ("h264", "hevc")
    }


@pytest.mark.parametrize("source", ["h264", "hevc"])
@pytest.mark.parametrize("codec", ["h264", "hevc"])
@pytest.mark.parametrize(
    "mode,scale,expected",
    [
        ("exact", None, [0, 17, 34, 51, 68, 85, 102, 119]),
        ("keyframes", Size(320, -1), [0, 20, 40, 60, 60, 80, 100, 100]),
    ],
)
def test_cuda_render(clips, tmp_path, source, codec, mode, scale, expected):
    output = tmp_path / "out.mp4"
    settings = Settings(
        speedup=17, mode=mode, codec=codec, scale=scale, require_hardware=True, jobs_per_gpu=1
    )
    devices = list(nvidia.discover())
    plan = make_plan(clips[source], output, settings, devices)
    assert plan.backend.name == "nvidia" and plan.devices == devices[: len(expected)]
    assert len(plan.chunks) == min(len(devices), len(expected))
    run_plan(plan)
    assert decode_indices(output) == expected
    with av.open(str(output)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == codec
        assert (stream.width, stream.height) == ((320, 180) if scale else (640, 360))
        packets = [p for p in container.demux(stream) if p.size]
        assert sorted(p.pts * p.time_base for p in packets) == [Fraction(i, 20) for i in range(8)]
        assert all(a.dts < b.dts for a, b in zip(packets, packets[1:], strict=False))


def test_cuda_frames_and_seeks(clips, tmp_path):
    from timelapse.scale import GpuScaler

    for device in nvidia.discover():
        with av.open(str(clips["h264"])) as source:
            stream = source.streams.video[0]
            decoder = Decoder(stream, device, "cuda")
            assert decoder.context.is_hwaccel
            picker = FramePicker(source, stream, decoder, keyframes_only=False, seek_ahead=2)
            scaler = GpuScaler(Size(1280, 720), "cuda")
            graph = None
            for t in (3.0, 1.0, 4.0):
                frame = picker.pick(t)
                assert frame.format.name == "cuda" and frame.time == t
                scaled = scaler(frame)
                assert scaled.format.name == "cuda" and scaled.width == 1280
                if graph is not None:
                    assert scaler._graph is graph
                graph = scaler._graph


def test_multiple_jobs_and_repeated_frames(clips, tmp_path):
    output = tmp_path / "out.mp4"
    settings = Settings(backend="nvidia", speedup=2, fps=Fraction(100), mode="exact", end=0.2, jobs_per_gpu=2)
    plan = make_plan(clips["hevc"], output, settings, ["0"])
    assert len(plan.chunks) == 2
    run_plan(plan)
    assert decode_indices(output) == [0, 0, 1, 1, 2, 2, 2, 3, 3, 4]
