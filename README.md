# timelapse

Turn long recordings into time-lapses on Intel Arc GPUs, Raspberry Pi or CPU. The default speedup is 300× and the default output is HEVC. Each worker selects source frames on the same time grid, resizes only the selected frames and writes an MP4 segment. The segments are joined without re-encoding.

## Usage

### Raspberry Pi 5 and Compute Module 5

On 64-bit Raspberry Pi OS Trixie, install uv and the Raspberry Pi build of FFmpeg with its development headers. The first sync builds PyAV 16.1.0 from source against the installed libraries. Use the same shell for these commands, or set `UV_PROJECT_ENVIRONMENT` again when returning to the project.

```bash
sudo apt install ffmpeg build-essential pkg-config libdrm-dev libavcodec-dev libavdevice-dev \
    libavfilter-dev libavformat-dev libavutil-dev libswresample-dev libswscale-dev
export UV_PROJECT_ENVIRONMENT=.venv-rpi
uv sync --locked --no-binary-package av --refresh-package av
uv run timelapse recording.mp4 --scale 1920x1080
uv run timelapse recording.mp4 --backend rpi --require-hardware
uv run timelapse recording.mp4 --backend cpu
```

The Pi decodes compatible 8-bit and 10-bit 4:2:0 HEVC via DRM and the `rpi-hevc-dec` driver. PyAV transfers decoded frames to RAM. The Pi uses software decoding for H.264 and warns when falling back. If hardware decoding fails during a chunk, it retries that chunk in software. Use `--require-hardware` to fail instead. Check access to the video, media, DMA heap and DRM nodes, including membership in the `video` and `render` groups. A PyAV wheel or a generic Debian FFmpeg build may lack Pi acceleration.

The Pi and CPU backends use FFmpeg swscale for resizing and encode 8-bit 4:2:0 with libx265 (HEVC, CRF 22) or libx264 (H.264, CRF 20). Both use the `veryfast` preset. The Pi uses one worker by default and four libx265 frame threads. AV1 output requires Intel.

For Docker, the ARM64 Trixie image builds its own PyAV against Raspberry Pi FFmpeg. Use the included Compose wrapper to discover the decoder and its matching media node each time you run a container. Without those devices the wrapper starts the service with software decoding available. The Pi test service requires the hardware.

```bash
docker compose build timelapse-rpi test-rpi
./compose-rpi run --rm timelapse-rpi recording.mp4 --scale 1920x1080
./compose-rpi run --rm test-rpi -q
```

### CPU

With Python 3.14 and uv, run `uv run timelapse recording.mp4 --backend cpu`. This requires a PyAV build with the chosen software encoder. The minimal Intel image omits libx265.

### Intel Arc

A 24-hour 4K recording becomes a 300× time-lapse in about 11 seconds on two Arc Pro B70s, or about 5 seconds when scaled to 1080p. The Intel container provides FFmpeg with VA-API and Intel's media driver. It reads H.264, HEVC and AV1 from MP4, MOV and MKV files, and writes the same three containers.

```bash
docker compose build timelapse
docker compose run --rm timelapse video.mp4                       # → video_300x.mp4
docker compose run --rm timelapse a.mp4 b.mp4 --speedup 600       # several inputs
docker compose run --rm timelapse clip.mp4 --speedup 60 --fps 30 -o clip_60x.mp4
docker compose run --rm timelapse video.mp4 --scale 1920x1080     # 4K in, 1080p out
docker compose run --rm timelapse clip.mp4 --dry-run              # show the plan only
```

### Options

In both Docker workflows the current folder is mounted at `/data`. Set `VIDEOS=/path/to/videos` to use another folder. On Intel, if your `render` group isn't GID 991, also set `RENDER_GID=$(getent group render | cut -d: -f3)`.

| Option | Default | |
|---|---|---|
| `--backend` | `auto` | Detect a Pi from its device tree, then look for Intel render nodes, otherwise use CPU. Choose `intel`, `rpi` or `cpu` explicitly to override |
| `--require-hardware` | off | Require hardware decoding. Pi scaling and encoding still use the CPU |
| `--speedup` | 300 | How many times faster than real time the output plays. A whole number, at least 2 |
| `--fps` | input's rate | Output frame rate. It doesn't change the speedup, only the smoothness |
| `--scale` | input's size | Output size as `WxH`. `-1` on one side keeps the aspect ratio, e.g. `1920x-1`. See [Scaling](#scaling) |
| `-o`, `--output` | `<input>_<speedup>x.mp4` | Output file: `.mp4`, `.mov` or `.mkv`. MOV can't hold AV1. The folder must be writable and the target must differ from every input |
| `--codec` | `hevc` | `hevc` (tagged `hvc1` for Apple players), `h264` or `av1` (Intel only) |
| `--quality` | 22 / 20 / 90 | CQP on Intel, CRF (0–51) on Pi/CPU. Lower is better |
| `--exact` / `--keyframes` | auto | How frames are picked; see below |
| `--start`, `--end` | whole file | Source range in seconds |
| `--device` | all Intel GPUs | Select Intel and use these render nodes, e.g. `/dev/dri/renderD128` |
| `--jobs-per-gpu` | 2 on Intel, 1 elsewhere | Parallel workers per Intel GPU, or total workers on Pi/CPU |
| `--dry-run` | off | Print the plan without starting the decoder or encoder |
| `--keep-temp` | off | Keep intermediate MP4 segments beside the output |

## How frames are picked

One output frame covers `speedup / fps` seconds of source. For example, 300x at 20 fps takes one frame every 15 s.

- **Nearest keyframe**: seeks and decodes a single keyframe per output frame, so it's the fastest. It's used when keyframes are close together compared with the step, or when the step is a whole number of keyframe intervals. With 1 s keyframes, any multiple of 20x at 20 fps qualifies.
- **Exact**: decodes forward from the keyframe before each point to the nearest frame. That's up to one GOP of extra decoding per output frame, with perfectly even timing. It's used otherwise, or with `--exact`.

Times on a 24 h 4K H.264 recording (16.67 fps, keyframes every 1.2 s, 40 GB) at 300x on two B70s. That's 4,798 output frames, or 4.8 minutes:

| Mode | 4K | `--scale 1920x1080` | Frames decoded |
|---|---|---|---|
| nearest keyframe | 10.7 s (1,464 MiB) | 5.2–5.3 s (595 MiB) | 4,798 |
| exact | 42.2 s (1,640 MiB) | 36.6 s (490 MiB) | 52,256 |

Scaled runs are faster because encoding 1080p frames is much cheaper than encoding 4K ones. At 4K, nearest-keyframe runs are limited by the encoder.

### Compute Module 5 measurements

These are short, synthetic tests on a four-core CM5 with Raspberry Pi FFmpeg 7.1.5 and PyAV 16.1.0. Each source has 160 4K frames at 20 fps, B-frames and a closed GOP of 10. A 21× speedup selects eight frames, decoding eight in keyframe mode and 36 in exact mode. The table shows mean wall time for two runs after a warm-up, with one worker and the `veryfast` preset. It includes process startup and remuxing.

| 4K input | Decoder | Output | Nearest keyframe | Exact |
|---|---|---|---|---|
| H.264 | CPU | 1080p HEVC | 2.01 s | 3.10 s |
| HEVC | CPU | 1080p HEVC | 2.08 s | 2.99 s |
| HEVC | DRM | 1080p HEVC | 1.96 s | 2.39 s |
| HEVC | DRM | 4K HEVC | 7.02 s | 7.24 s |
| HEVC | DRM | 1080p H.264 | 0.61 s | 1.04 s |

The [full 40-case comparison](benchmarks/cm5.csv) includes two workers and the `ultrafast` preset. The Pi reported no throttling. With one worker and `veryfast`, swscale averaged 8.9 ms per selected 1080p frame. It took under 4% of worker time for HEVC output and up to 14% for H.264. Encoding dominated the HEVC runs.

A separate 300× check on a 24-hour 4K H.264 camera recording produced 5,762 frames of 1080p HEVC at 20 fps (288.1 s). That run overlapped development work and used automatic x265 threading, so its timing is excluded from the comparison.

## Scaling

On Pi/CPU, `--scale WxH` uses a reusable swscale context. On Intel it resizes each output frame with FFmpeg's `scale_vaapi` filter. Frames go from the decoder through the scaler to the encoder without leaving GPU memory. Scaling takes about 0.1 ms per frame, and the smaller encode more than makes up for it. Only the output frames are scaled, not every frame decoded on the way to them. With `-1` on one side, that side is computed from the input's aspect ratio, so `--scale 1920x-1` gives 1920x1080 for 16:9 input and 1920x1440 for 4:3.

On the B70, `scale_vaapi`'s `default`, `fast` and `hq` modes produce identical output. Scaling 4K camera frames to 1080p measured 43.2 dB PSNR against a software Lanczos scale, better than software bilinear (38.4 dB).

Limitations:

- **Exact size, no cropping or padding.** If `WxH` has a different aspect ratio from the input, the picture is stretched. The plan prints a warning when that happens. Use `-1` on one side to avoid it.
- **Upscales too.** Inputs smaller than `WxH` are scaled up. Inputs already at that size pass through unscaled.
- **One size per run.** With several inputs, each is scaled to the same `WxH`. A `-1` side is computed separately for each input.
- **Even sizes only.** 4:2:0 video needs even dimensions, so odd values are rejected. A side computed from `-1` is rounded to the nearest even number, which can be a pixel off the exact aspect ratio.
- **Stored pixels.** Sizes and aspect ratios use the frame's stored width and height. Rotation metadata and non-square pixels are ignored.
- **Color.** There is no HDR tone mapping. Pi/CPU output is always 8-bit 4:2:0. Intel preserves the input format and has been tested with 8-bit 4:2:0 H.264.
- **Intel scaling.** The driver chooses the algorithm. CPU scaling on the Intel host would cost about 10 ms per frame, including 6.5 ms to copy each 4K frame out of GPU memory, plus 3–4.4 ms to scale it.
- **The Intel GPU bridge requires PyAV 18.1 and FFmpeg 8.** PyAV can't pass a GPU frames context to a filter graph, so `scale.py` makes that one libavfilter call through ctypes, using struct offsets pinned for these versions. With any other version, `--scale` refuses to run instead of guessing. After upgrading either, check the offsets: `tests/test_scale.py` checks the ones it can on the host, and the GPU tests cover the rest.

## Development

For native Pi tests use the [Pi setup](#raspberry-pi-5-and-compute-module-5) above and run `TEST_RPI=1 uv run pytest` to require a working decoder. The commands below cover the Intel workflow.

```bash
uv sync                                   # host: PyAV's PyPI wheel, enough for unit tests
uv run pytest                             # hardware tests depend on available devices
uv run ruff check
uv run ruff format --check
docker compose build test timelapse       # rebuild after every change; the images contain the code
docker compose run --rm test              # everything, including GPU end-to-end tests
```

The backend tests render synthetic videos whose frames have their frame number painted into the pixels. That lets them check exactly which source frame was picked for every output frame.

### Intel container and PyAV 18.1.0

- **PyAV's PyPI wheels can't use these GPUs.** They bundle an FFmpeg built without VA-API, and on Linux FFmpeg's QSV support needs VA-API too. So the image compiles PyAV from source (`--no-binary-package av`) against its own FFmpeg.
- **The image builds FFmpeg 8.1 itself**, on Alpine 3.24, with only the decoders, encoders, filters and containers timelapse uses. Distribution builds link dozens of libraries for codecs, fonts and displays. Ubuntu 26.04's FFmpeg made the image 744 MB, and this build makes it 129 MB (48 MB compressed). To read another codec or container, add it to the `configure` flags in the Dockerfile's `ffmpeg` stage.
- **PyAV 19 requires FFmpeg 9**, hence the pin. To move to av 19+, bump `FFMPEG_VERSION` and its checksum in the Dockerfile, and re-check `scale.py`'s pinned offsets (see [Scaling](#scaling)).

### Layout

| Module | |
|---|---|
| `cli.py` | Typer CLI and Rich progress |
| `pipeline.py` | Planning; runs chunks in a process pool |
| `worker.py` | Shared frame picker, decoder state, timestamp checks and MP4 segment writing |
| `backend.py` | Device discovery, backend selection, decoder, scaler and encoder setup |
| `size.py` | Shared output-size math |
| `scale.py` | Intel `scale_vaapi` filter graphs and ctypes bridge |
| `concat.py` | Joins segments into the final MP4 |
| `probe.py` | Video info and keyframe spacing (demuxing only) |
| `sampling.py` | Pure logic: sample grid, chunks, mode choice |
| `gpu.py` | Finds Intel render nodes; checks VA-API encoding |
