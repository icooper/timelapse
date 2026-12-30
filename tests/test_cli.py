import os
from fractions import Fraction
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner
from videos import make_video

from timelapse.cli import app, default_output, parse_rate, parse_size
from timelapse.probe import keyframe_stats, probe
from timelapse.scale import Size


@pytest.mark.parametrize(
    "text,rate", [("25", 25), ("29.97", Fraction(2997, 100)), ("30000/1001", Fraction(30000, 1001))]
)
def test_parse_rate(text, rate):
    assert parse_rate(text) == rate


@pytest.mark.parametrize("text", ["0", "-5", "abc", "1/0"])
def test_parse_rate_rejects_bad_values(text):
    with pytest.raises(typer.BadParameter):
        parse_rate(text)


@pytest.mark.parametrize(
    "text,size", [("1920x1080", Size(1920, 1080)), ("1920X-1", Size(1920, -1)), ("-1x720", Size(-1, 720))]
)
def test_parse_size(text, size):
    assert parse_size(text) == size


@pytest.mark.parametrize("text", ["1920", "1920x1080x2", "wxh", "0x1080", "1921x1080", "-1x-1", "-2x720"])
def test_parse_size_rejects_bad_values(text):
    with pytest.raises(typer.BadParameter):
        parse_size(text)


def test_default_output_names_by_speedup():
    assert default_output(Path("/v/clip.mp4"), 300) == Path("/v/clip_300x.mp4")
    assert default_output(Path("clip.mov"), 60) == Path("clip_60x.mp4")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("video") / "clip.mp4", seconds=60, fps=20, gop=20)


def test_probe_and_keyframe_stats(clip):
    info = probe(clip)
    assert (info.width, info.height, info.codec, info.frame_rate) == (640, 360, "h264", 20)
    assert info.duration == pytest.approx(60, abs=0.1)
    kf = keyframe_stats(clip, info)
    assert kf.typical == pytest.approx(1.0)
    assert kf.worst == pytest.approx(1.0)


def test_dry_run_shows_plan_without_touching_the_gpu(clip):
    result = CliRunner().invoke(
        app,
        [
            str(clip),
            "--speedup",
            "100",
            "--device",
            "/dev/dri/renderD128",
            "--device",
            "/dev/dri/renderD130",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "12 frames" in result.output  # 60s / (100 / 20 fps) = 12 samples
    assert "nearest keyframe" in result.output
    assert "4 chunks" in result.output


def flat(output: str) -> str:
    """CLI output without Rich's error box and line wrapping."""
    return " ".join(output.replace("│", " ").split())


def dry_run(clip, *args: str):
    return CliRunner().invoke(app, [str(clip), *args, "--device", "/dev/dri/renderD128", "--dry-run"])


@pytest.mark.parametrize("speedup", ["1", "0", "-5", "2.5", "abc"])
def test_speedup_must_be_an_integer_above_one(clip, speedup):
    result = dry_run(clip, "--speedup", speedup)
    assert result.exit_code == 2, result.output
    assert "--speedup" in result.output


@pytest.mark.parametrize("size", ["320x-1", "-1x180"])
def test_dry_run_shows_scaling(clip, size):
    result = dry_run(clip, "--scale", size)
    assert result.exit_code == 0, result.output
    assert "scaling 640x360 → 320x180" in result.output
    assert "aspect ratio" not in result.output


def test_dry_run_warns_when_scaling_stretches(clip):
    result = dry_run(clip, "--scale", "320x320")
    assert result.exit_code == 0, result.output
    assert "changes the aspect ratio" in result.output


def test_output_with_several_inputs_is_rejected(clip):
    result = CliRunner().invoke(app, [str(clip), str(clip), "-o", "out.mp4", "--dry-run"])
    assert result.exit_code != 0


@pytest.mark.parametrize("name", ["out.mp4", "out.mov", "out.mkv", "out.MP4"])
def test_output_containers_are_accepted(clip, tmp_path, name):
    result = dry_run(clip, "-o", str(tmp_path / name))
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "name,message",
    [("out.webm", "can't write .webm files"), ("out", "can't write files without an extension")],
)
def test_output_needs_a_supported_extension(clip, tmp_path, name, message):
    result = dry_run(clip, "-o", str(tmp_path / name))
    assert result.exit_code == 2, result.output
    assert f"{message}; use .mp4, .mov or .mkv" in flat(result.output)


def test_output_folder_is_rejected(clip, tmp_path):
    result = dry_run(clip, "-o", str(tmp_path))
    assert result.exit_code == 2, result.output
    assert "is a folder; name the output file" in flat(result.output)


def test_output_folder_must_exist(clip, tmp_path):
    result = dry_run(clip, "-o", str(tmp_path / "missing" / "out.mp4"))
    assert result.exit_code == 1, result.output
    assert "missing: it doesn't exist" in flat(result.output)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_output_folder_must_be_writable(clip, tmp_path):
    folder = tmp_path / "locked"
    folder.mkdir(mode=0o555)
    result = dry_run(clip, "-o", str(folder / "out.mp4"))
    assert result.exit_code == 1, result.output
    assert "locked: this user doesn't have permission" in flat(result.output)


def test_output_folder_must_be_a_folder(clip, tmp_path):
    (tmp_path / "file").touch()
    result = dry_run(clip, "-o", str(tmp_path / "file" / "out.mp4"))
    assert result.exit_code == 1, result.output
    assert "file: it isn't a folder" in flat(result.output)


def test_mov_output_rejects_av1(clip, tmp_path):
    result = dry_run(clip, "--codec", "av1", "-o", str(tmp_path / "out.mov"))
    assert result.exit_code == 2, result.output
    assert ".mov files can't hold av1; use .mp4 or .mkv" in flat(result.output)


def test_input_without_decoder_has_a_clean_error(clip, tmp_path):
    source = tmp_path / "unknown.mp4"
    # Leave the video track intact but give it an unrecognized sample entry.
    source.write_bytes(clip.read_bytes().replace(b"avc1", b"zzzz"))
    result = dry_run(source)
    assert result.exit_code == 1
    assert "decoder" in result.output and "unknown.mp4" in result.output


@pytest.mark.parametrize("collision", ["same", "hardlink", "symlink", "another input"])
def test_outputs_must_not_overwrite_inputs(clip, tmp_path, collision):
    target = tmp_path / "out.mp4"
    if collision == "same":
        target = clip
    elif collision == "hardlink":
        target.hardlink_to(clip)
    elif collision == "symlink":
        target.symlink_to(clip)
    if collision == "another input":
        second = default_output(clip, 300)
        second.touch()
        result = CliRunner().invoke(app, [str(clip), str(second), "--dry-run"])
    else:
        result = dry_run(clip, "-o", str(target))
    assert result.exit_code != 0
    assert "overwrite" in result.output
