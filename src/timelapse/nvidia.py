"""Discover CUDA ordinals as seen by FFmpeg, including within GPU-restricted containers."""

import ctypes

ENCODERS = {"h264": "h264_nvenc", "hevc": "hevc_nvenc"}


def discover() -> dict[str, str]:
    # /dev/nvidia* and nvidia-smi indices need not match CUDA_VISIBLE_DEVICES.
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return {}
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        return {}
    devices = {}
    for index in range(count.value):
        # A missing display name must not hide a card from codec preflight.
        devices[str(index)] = "unknown model"
        device = ctypes.c_int()
        if driver.cuDeviceGet(ctypes.byref(device), index):
            continue
        name = ctypes.create_string_buffer(256)
        if not driver.cuDeviceGetName(name, len(name), device.value):
            devices[str(index)] = name.value.decode(errors="replace")
    return devices
