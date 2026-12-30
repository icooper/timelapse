"""Select a decoder, scaler and encoder for this input before starting workers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from pathlib import Path

import av
from av.codec.context import CodecContext
from av.codec.hwaccel import HWAccel, HWDeviceType
from av.video.reformatter import VideoReformatter

from timelapse.errors import TimelapseError
from timelapse.gpu import ENCODERS, check_device, discover_intel_gpus
from timelapse.probe import VideoInfo
from timelapse.size import Size

SOFTWARE_ENCODERS = {"hevc": "libx265", "h264": "libx264"}


class BackendName(StrEnum):
    auto = "auto"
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
        if self.name == "intel":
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
        if self.name == "intel":
            from timelapse.scale import GpuScaler

            return GpuScaler(size)
        return partial(VideoReformatter().reformat, width=size.width, height=size.height, format="yuv420p")


def decoder_context(stream, device: str, decoder: str):
    source = stream.codec_context
    hwaccel = None
    if decoder == "vaapi":
        hwaccel = HWAccel("vaapi", device, allow_software_fallback=False, is_hw_owned=True)
    elif decoder == "drm":
        # Pi FFmpeg discovers the media/video pair itself. PyAV transfers DRM frames to RAM.
        hwaccel = HWAccel("drm", allow_software_fallback=False)
    context = CodecContext.create(source.codec, "r", hwaccel=hwaccel)
    # Unlike av.open(), CodecContext.create() can silently omit the accelerator.
    if hwaccel and not context.is_hwaccel:
        raise RuntimeError(f"{source.name} can't be decoded with {decoder} on {device}")
    context.extradata = source.extradata
    # PyAV presets VA-API, making FFmpeg's AV1 decoder skip format negotiation.
    if decoder == "vaapi" and source.pix_fmt:
        context.pix_fmt = source.pix_fmt
    return context


def select_backend(
    name: str, devices: list[str] | None, info: VideoInfo, output: str, require_hardware: bool
) -> Backend:
    if devices and name not in ("auto", "intel"):
        raise TimelapseError("--device selects an Intel GPU, use --backend intel or omit --device")
    automatic = name == "auto"
    if automatic:
        if devices:
            name = "intel"
        elif is_pi():
            name = "rpi"
        else:
            devices = discover_intel_gpus()
            name = "intel" if devices else "cpu"
    if name == "intel":
        devices = devices or discover_intel_gpus()
        if not devices:
            raise TimelapseError("no Intel GPU render nodes found, pass --device or check /dev/dri")
        return Backend(name, devices, "vaapi", ENCODERS[output])
    if name not in ("cpu", "rpi"):
        raise TimelapseError(f"unknown backend {name!r}")
    if output not in SOFTWARE_ENCODERS:
        raise TimelapseError(f"{name} doesn't support {output} output, use --codec hevc or h264")
    encoder = SOFTWARE_ENCODERS[output]
    if name == "rpi":
        reason = drm_unavailable(info)
    elif automatic:
        reason = "no Intel GPU or Raspberry Pi detected"
    else:
        reason = "CPU uses software decoding"
    if reason is None:
        return Backend(name, [name], "drm", encoder, allow_fallback=not require_hardware)
    if require_hardware:
        raise TimelapseError(f"{reason}. Omit --require-hardware to allow software decoding")
    warning = f"{reason}. Using software decoding" if automatic or name == "rpi" else None
    return Backend(name, [name], "software", encoder, warning)
