"""Select a decoder, scaler and encoder for this input before starting workers."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from pathlib import Path

import av
from av.codec.context import CodecContext
from av.codec.hwaccel import HWAccel, HWDeviceType
from av.video.reformatter import VideoReformatter

from timelapse import nvidia
from timelapse.errors import TimelapseError
from timelapse.gpu import ENCODERS, check_device, discover_intel_gpus
from timelapse.probe import VideoInfo
from timelapse.size import Size

SOFTWARE_ENCODERS = {"hevc": "libx265", "h264": "libx264"}


class BackendName(StrEnum):
    auto = "auto"
    nvidia = "nvidia"
    intel = "intel"
    rpi = "rpi"
    cpu = "cpu"


def is_pi(compatible: Path | None = None) -> bool:
    # Docker masks /sys/firmware. Compose mounts just the compatible property read-only.
    if compatible is None:
        compatible = Path("/sys/firmware/devicetree/base/compatible")
        if not compatible.exists():
            compatible = Path("/run/timelapse/compatible")
    try:
        return any(entry.startswith(b"raspberrypi,") for entry in compatible.read_bytes().split(b"\0"))
    except OSError:
        return False


def pi_decoder(sysfs: Path = Path("/sys/class/video4linux"), dev: Path = Path("/dev")) -> Path | None:
    for node in sysfs.glob("video*"):
        try:
            if (node / "name").read_text().strip() == "rpi-hevc-dec":
                return dev / node.name
        except OSError:
            continue
    return None


def drm_unavailable(info: VideoInfo) -> str | None:
    if info.codec != "hevc":
        return f"the Pi accelerates only HEVC, this input is {info.codec}"
    if info.pix_fmt and info.pix_fmt not in ("yuv420p", "yuv420p10le"):
        return f"the Pi needs 8-bit or 10-bit 4:2:0 HEVC, this input is {info.pix_fmt}"
    node = pi_decoder()
    if node is None:
        return "no rpi-hevc-dec device found"
    if not node.exists():
        return f"{node} is missing, check device passthrough"
    if not os.access(node, os.R_OK | os.W_OK):
        return f"no permission to use {node}, check video group membership"
    if not any(
        c.device_type == HWDeviceType.drm and c.is_supported for c in av.Codec("hevc", "r").hardware_configs
    ):
        return "PyAV lacks DRM HEVC support, rebuild it against Raspberry Pi FFmpeg"
    return None


@dataclass(frozen=True)
class Backend:
    name: str
    devices: list[str]
    decoder: str
    encoder: str
    warning: str | None = None
    allow_fallback: bool = False

    def check(self, scaling: bool) -> None:
        if self.name == "intel":
            from timelapse.scale import unsupported_reason

            if not av.__version__.startswith("18.1."):
                raise TimelapseError("Intel requires PyAV 18.1 with VA-API, use the Intel container")
            for device in self.devices:
                if error := check_device(device, self.encoder):
                    raise TimelapseError(f"{device} can't encode with {self.encoder}: {error}")
            if scaling and (reason := unsupported_reason()):
                raise TimelapseError(f"--scale: {reason}")
        elif self.encoder not in av.codecs_available:
            raise TimelapseError(
                f"PyAV lacks {self.encoder}, install FFmpeg with that encoder and rebuild PyAV"
            )

    def create_encoder(self, segment, device, fps, quality):
        if self.name == "nvidia":
            encoder = segment.add_stream(
                self.encoder,
                rate=fps,
                options={"rc": "constqp", "qp": str(quality), "preset": "p4"},
                hwaccel=HWAccel("cuda", device, is_hw_owned=True),
            )
            encoder.pix_fmt = "cuda"
        elif self.name == "intel":
            encoder = segment.add_stream(
                self.encoder,
                rate=fps,
                hwaccel=HWAccel("vaapi", device),
                options={"rc_mode": "CQP", "global_quality": str(quality)},
            )
            # Adopt the first frame's VA-API context, keeping the entire path on the GPU.
            encoder.pix_fmt = "vaapi"
        else:
            options = {"crf": str(quality), "preset": "veryfast"}
            if self.encoder == "libx265":
                options["x265-params"] = "log-level=error"
                if is_pi():
                    # The CM5 exposes eight NUMA nodes to x265 on the host and none
                    # in Docker. Use the four cores for frame parallelism in both.
                    options["x265-params"] += ":pools=none:frame-threads=4"
            encoder = segment.add_stream(self.encoder, rate=fps, options=options)
            encoder.pix_fmt = "yuv420p"
        return encoder

    def scaler(self, size: Size):
        if self.name in ("intel", "nvidia"):
            from timelapse.scale import GpuScaler

            return GpuScaler(size, self.decoder)
        return partial(VideoReformatter().reformat, width=size.width, height=size.height, format="yuv420p")


def decoder_context(stream, device: str, decoder: str, *, separate_context: bool = False):
    source = stream.codec_context
    hwaccel = None
    if decoder in ("vaapi", "cuda"):
        # PyAV normally uses one primary CUDA context per process. Model separate
        # worker contexts when probing multiple sessions in the parent.
        options = {"primary_ctx": "0"} if separate_context else None
        hwaccel = HWAccel(decoder, device, allow_software_fallback=False, is_hw_owned=True, options=options)
    elif decoder == "drm":
        # Pi FFmpeg discovers the media/video pair itself. PyAV transfers DRM frames to RAM.
        hwaccel = HWAccel("drm", allow_software_fallback=False)
    context = CodecContext.create(source.codec, "r", hwaccel=hwaccel)
    # Unlike av.open(), CodecContext.create() can silently omit the accelerator.
    if hwaccel and not context.is_hwaccel:
        raise RuntimeError(f"{source.name} can't be decoded with {decoder} on {device}")
    context.extradata = source.extradata
    # PyAV presets VA-API, making FFmpeg's AV1 decoder skip format negotiation.
    if decoder in ("vaapi", "cuda") and source.pix_fmt:
        context.pix_fmt = source.pix_fmt
    return context


def _device_backend(devices: list[str]) -> str:
    if len(set(devices)) != len(devices):
        raise TimelapseError("duplicate --device, use --jobs-per-gpu for more workers")
    if all(d.isascii() and d.isdecimal() for d in devices):
        return "nvidia"
    if all(d.startswith("/dev/dri/") for d in devices):
        return "intel"
    raise TimelapseError("use either numeric NVIDIA indices or Intel /dev/dri/ paths for --device")


def _nvidia_backend(
    devices: list[str] | None,
    info: VideoInfo,
    output: str,
    check: Callable[[Backend], dict[str, str]] | None,
) -> Backend | None:
    visible = nvidia.discover()
    if not visible:
        return None
    if devices and (missing := set(devices) - visible.keys()):
        raise TimelapseError(f"NVIDIA GPU {min(missing)} unavailable, visible indices: {', '.join(visible)}")
    if output not in nvidia.ENCODERS:
        raise TimelapseError(f"NVIDIA doesn't support {output} output, use --codec hevc or h264")
    if info.codec not in nvidia.ENCODERS or info.pix_fmt not in ("yuv420p", "yuvj420p"):
        raise TimelapseError(f"NVIDIA needs 8-bit 4:2:0 H.264 or HEVC, got {info.codec} {info.pix_fmt}")
    backend = Backend("nvidia", devices or list(visible), "cuda", nvidia.ENCODERS[output])
    if check is None:
        return backend
    failures = check(backend)
    usable = [d for d in backend.devices if d not in failures]
    warning = ". ".join(f"NVIDIA GPU {d} ({visible[d]}): {error}" for d, error in failures.items())
    if failures and (devices or not usable):
        raise TimelapseError(warning)
    return replace(backend, devices=usable, warning=warning or None)


def select_backend(
    name: str,
    devices: list[str] | None,
    info: VideoInfo,
    output: str,
    require_hardware: bool,
    check_cuda: Callable[[Backend], dict[str, str]] | None = None,
    *,
    scaling: bool = False,
    dry_run: bool = False,
) -> Backend:
    if devices:
        selected = _device_backend(devices)
        if name not in ("auto", selected):
            raise TimelapseError(f"--device selects {selected}, use --backend {selected} or omit --device")
        name = selected
    automatic = name == "auto"
    warning = None
    if automatic or name == "nvidia":
        try:
            if candidate := _nvidia_backend(devices, info, output, check_cuda):
                return candidate
            if not automatic:
                raise TimelapseError("no visible NVIDIA GPU, check the driver and container GPU access")
        except TimelapseError as exc:
            if not automatic:
                raise
            warning = str(exc)
    if automatic:
        devices = discover_intel_gpus()
        name = "intel" if devices else "rpi" if is_pi() else "cpu"
    if name == "intel":
        devices = devices or discover_intel_gpus()
        if not devices:
            raise TimelapseError("no Intel GPU render nodes found, pass --device or check /dev/dri")
        candidate = Backend(name, devices, "vaapi", ENCODERS[output], warning)
        if dry_run:
            return candidate
        try:
            candidate.check(scaling)
            return candidate
        except TimelapseError as exc:
            if not automatic:
                raise
            warning = f"{warning}. {exc}" if warning else str(exc)
            name = "rpi" if is_pi() else "cpu"
    if name not in ("cpu", "rpi"):
        raise TimelapseError(f"unknown backend {name!r}")
    if output not in SOFTWARE_ENCODERS:
        raise TimelapseError(f"{name} doesn't support {output} output, use --codec hevc or h264")
    encoder = SOFTWARE_ENCODERS[output]
    if name == "rpi":
        reason = drm_unavailable(info)
    elif automatic:
        reason = "no usable NVIDIA, Intel or Raspberry Pi hardware"
    else:
        reason = "CPU uses software decoding"
    if reason is None:
        return Backend(name, [name], "drm", encoder, warning, allow_fallback=not require_hardware)
    if warning:
        reason = f"{warning}. {reason}"
    if require_hardware:
        raise TimelapseError(f"{reason}. Omit --require-hardware to allow software decoding")
    warning = f"{reason}. Using software decoding" if automatic or name == "rpi" else None
    return Backend(name, [name], "software", encoder, warning)
