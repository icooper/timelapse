"""NVIDIA selection and resource contention, independent of the host's GPUs."""

from dataclasses import replace

import pytest
from typer.testing import CliRunner
from videos import make_video

from timelapse import backend, nvidia, pipeline
from timelapse.cli import app
from timelapse.errors import TimelapseError
from timelapse.nvidia import discover
from timelapse.pipeline import Settings, make_plan


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("nvidia") / "clip.mp4", seconds=6)


@pytest.fixture(autouse=True)
def hardware(monkeypatch):
    monkeypatch.setattr(nvidia, "discover", lambda: {"0": "First", "1": "Second"})
    monkeypatch.setattr(backend, "discover_intel_gpus", lambda: [])
    monkeypatch.setattr(backend, "is_pi", lambda: False)
    monkeypatch.setattr(backend, "check_device", lambda *args: None)
    monkeypatch.setattr(backend.av, "__version__", "18.1.0")
    monkeypatch.setattr(pipeline, "check_nvidia", lambda *args: None)


def test_driver_discovery(monkeypatch):
    class Driver:
        def cuInit(self, flags):
            return 0

        def cuDeviceGetCount(self, count):
            count._obj.value = 2
            return 0

        def cuDeviceGet(self, device, index):
            device._obj.value = index + 4
            return 0

        def cuDeviceGetName(self, buf, length, device):
            buf.value = f"Card {device}".encode()
            return 0

    monkeypatch.setattr(nvidia.ctypes, "CDLL", lambda lib: Driver())
    assert discover() == {"0": "Card 4", "1": "Card 5"}
    monkeypatch.setattr(Driver, "cuDeviceGetName", lambda *args: 1)
    assert list(discover()) == ["0", "1"]

    def absent(lib):
        raise OSError

    monkeypatch.setattr(nvidia.ctypes, "CDLL", absent)
    assert discover() == {}


def test_precedence(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "is_pi", lambda: True)
    monkeypatch.setattr(backend, "discover_intel_gpus", lambda: ["/dev/dri/renderD128"])
    args = clip, tmp_path / "out.mp4", Settings(speedup=17, jobs_per_gpu=2)
    plan = make_plan(*args)
    assert plan.backend.name == "nvidia"
    assert [plan.device_for(c) for c in plan.chunks] == ["0", "1", "0", "1"]
    monkeypatch.setattr(pipeline, "check_nvidia", lambda *args: "busy")
    plan = make_plan(*args)
    assert plan.backend.name == "intel" and "busy" in plan.backend.warning
    monkeypatch.setattr(backend, "discover_intel_gpus", lambda: [])
    assert make_plan(*args).backend.name == "rpi"


def test_partial_capacity(clip, tmp_path, monkeypatch):
    calls = []

    def check(device, jobs, *args):
        calls.append((device, jobs))
        return "out of memory" if device == "1" else None

    monkeypatch.setattr(pipeline, "check_nvidia", check)
    args = clip, tmp_path / "out.mp4", Settings(speedup=17, jobs_per_gpu=2, require_hardware=True)
    plan = make_plan(*args)
    assert sorted(calls) == [("0", 2), ("0", 2), ("1", 2)]
    assert plan.devices == ["0"] and "out of memory" in plan.backend.warning
    assert len(plan.chunks) == 2 and plan.frames == 8
    with pytest.raises(TimelapseError, match="GPU 1"):
        make_plan(*args, devices=["0", "1"])


def test_no_capacity(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "check_nvidia", lambda *args: "busy")
    args = clip, tmp_path / "out.mp4"
    plan = make_plan(*args, Settings(speedup=17))
    assert plan.backend.name == "cpu" and "busy" in plan.backend.warning
    assert len(plan.chunks) == 1
    for settings in (Settings(require_hardware=True), Settings(backend="nvidia")):
        with pytest.raises(TimelapseError, match="busy"):
            make_plan(*args, settings)


def test_incompatible_input(clip, tmp_path, monkeypatch):
    info = replace(pipeline.probe(clip), pix_fmt="yuv420p10le", codec="hevc")
    monkeypatch.setattr(pipeline, "probe", lambda source: info)
    args = clip, tmp_path / "out.mp4"
    assert make_plan(*args, Settings()).backend.name == "cpu"
    with pytest.raises(TimelapseError, match="8-bit"):
        make_plan(*args, Settings(backend="nvidia"))


@pytest.mark.parametrize(
    "args",
    [
        ["--device", "0", "--device", "0"],
        ["--device", "0", "--device", "/dev/dri/renderD128"],
        ["--device", "2"],
        ["--backend", "intel", "--device", "0"],
        ["--backend", "nvidia", "--device", "bad"],
        ["--backend", "nvidia", "--codec", "av1"],
        ["--backend", "nvidia", "--quality", "52"],
    ],
)
def test_bad_options(clip, args):
    result = CliRunner().invoke(app, [str(clip), "--dry-run", *args])
    assert result.exit_code == 1 and "❌" in result.output, result.output


def test_nvidia_dry_run(clip, monkeypatch):
    monkeypatch.setattr(pipeline, "check_nvidia", lambda *args: pytest.fail("opened codecs"))
    result = CliRunner().invoke(app, [str(clip), "--device", "1", "--scale", "320x-1", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "scale_cuda" in result.output and "hevc_nvenc" in result.output
    assert "GPU 1" in result.output and "1 chunk" in result.output


def test_bad_quality_before_preflight(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "check_nvidia", lambda *args: pytest.fail("opened codecs"))
    with pytest.raises(TimelapseError, match="quality"):
        make_plan(clip, tmp_path / "bad.mp4", Settings(quality=52))


def test_preflight_rejects_software_frame(clip, tmp_path, monkeypatch):
    from timelapse import worker

    monkeypatch.setattr(pipeline, "check_nvidia", worker.check_nvidia)
    monkeypatch.setattr(worker.av, "__version__", "18.1.0")
    monkeypatch.setattr(worker.av, "codecs_available", {"h264_nvenc"})
    monkeypatch.setattr(worker, "decoder_context", lambda stream, *args, **kwargs: stream.codec_context)
    with pytest.raises(TimelapseError, match="software frame"):
        make_plan(clip, tmp_path / "bad.mp4", Settings(backend="nvidia", codec="h264"))


def test_fewer_frames_than_workers(clip, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "check_nvidia", lambda device, jobs, *args: calls.append(jobs))
    plan = make_plan(clip, tmp_path / "out.mp4", Settings(jobs_per_gpu=3))
    assert len(plan.chunks) == 1 and calls == [1]
    assert plan.devices == ["0"]
    calls.clear()
    make_plan(clip, tmp_path / "out.mp4", Settings(), ["0", "1"])
    assert calls == [1, 1]


def test_two_frames_use_one_session_per_device(clip, tmp_path, monkeypatch):
    def limited(device, jobs, *args):
        return "only one session" if jobs > 1 else None

    monkeypatch.setattr(pipeline, "check_nvidia", limited)
    plan = make_plan(clip, tmp_path / "out.mp4", Settings(speedup=60, jobs_per_gpu=2))
    assert plan.devices == ["0", "1"] and len(plan.chunks) == 2


def test_shared_session_limit(clip, tmp_path, monkeypatch):
    held = []

    def limited(device, jobs, *args):
        stack = args[-1]
        if held:
            return "shared session limit"
        held.append(device)
        stack.callback(held.pop)
        return None

    monkeypatch.setattr(pipeline, "check_nvidia", limited)
    plan = make_plan(clip, tmp_path / "out.mp4", Settings(speedup=17, jobs_per_gpu=1))
    assert plan.devices == ["0"] and "shared session limit" in plan.backend.warning
    assert not held


def test_auto_skips_unusable_intel_after_nvidia(clip, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "check_nvidia", lambda *args: "busy")
    monkeypatch.setattr(backend, "discover_intel_gpus", lambda: ["/dev/dri/renderD128"])
    monkeypatch.setattr(backend, "check_device", lambda *args: "no VA-API")
    plan = make_plan(clip, tmp_path / "out.mp4", Settings())
    assert plan.backend.name == "cpu"
    assert "busy" in plan.backend.warning and "no VA-API" in plan.backend.warning


def test_redistributes_short_clip_after_a_card_fails(clip, tmp_path, monkeypatch):
    calls = []

    def check(device, count, *args):
        calls.append((device, count))
        if device == "1" or count > 1:
            return "busy"
        return None

    monkeypatch.setattr(pipeline, "check_nvidia", check)
    plan = make_plan(clip, tmp_path / "out.mp4", Settings(speedup=60, jobs_per_gpu=2))
    assert calls == [("0", 1), ("1", 1), ("0", 2)]
    assert plan.backend.name == "cpu"


def test_default_worker_count(clip, tmp_path, monkeypatch):
    checks = []
    monkeypatch.setattr(pipeline, "check_nvidia", lambda device, count, *args: checks.append(count))
    plan = make_plan(clip, tmp_path / "out.mp4", Settings(speedup=17))
    assert checks == [3, 3] and len(plan.chunks) == 6
