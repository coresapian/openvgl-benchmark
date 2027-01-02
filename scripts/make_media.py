#!/usr/bin/env python3
"""Render README media from the benchmark PLY outputs at full quality.

Every point in each PLY is drawn. There is no subsample, stride, cap, or
percentile crop anywhere in this script: source count equals drawn count,
checked per render with a hard error and recorded in the manifest from the
actual renders.

Outputs (in $BENCH_DIR/media, default beside this repository):
  hero.png                    2560x1036 lossless PNG master, both models,
                              top view, 56 px label band over a 980 px panel
  preview-openvgl.png         2560x1036 lossless PNG master, top and front
  preview-vggt-omega.png      2560x1036 lossless PNG master, top and front
  turntable.master.mkv        2560x1122, 30 fps, 360 frames, FFV1
                              mathematically lossless master, 56 px label
                              band over a 1066 px panel
  turntable.distribution.gif  1280x561, 25 fps, 300 frames, labeled lossy
                              distribution copy for the README
  memory-chart.png            2560x972 lossless PNG master
  readme-banner.png           tracked artwork, recorded in the manifest
                              when present under assets/ (not rendered)
  media.manifest.json         measured counts, dimensions, settings, hashes,
                              and master/distribution roles

Tracked copies are also written under $BENCH_DIR/assets (hero.png,
memory-chart.png, turntable.distribution.gif, media.manifest.json) and
$BENCH_DIR/results (preview-openvgl.png, preview-vggt-omega.png), whether
$BENCH_DIR is the repository root or a benchmark run folder. The FFV1
master stays only in media/: at about 128 MB it is over the 100 MB hosting
file limit, so it is generated beside the distribution copy, not committed.

Every output is written to a temporary name in its destination directory
and moved into place with os.replace, and the manifest is rewritten
atomically after each output completes, so a failure leaves a consistent
manifest describing exactly the outputs that finished.

Run where the benchmark outputs live; set BENCH_DIR to the run folder.
"""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import check_ply_body_size, read_ply_header  # noqa: E402

BASE = Path(os.environ.get("BENCH_DIR", Path(__file__).resolve().parent.parent))
OUT = BASE / "media"
WIDTH = 2560
LABEL_BAND = 56
HERO_PANEL_HEIGHT = 980
HERO_HEIGHT = HERO_PANEL_HEIGHT + LABEL_BAND  # 1036
TURNTABLE_PANEL_HEIGHT = 1066
TURNTABLE_HEIGHT = TURNTABLE_PANEL_HEIGHT + LABEL_BAND  # 1122
CHART_HEIGHT = 972
FPS = 30
FRAMES = 360  # one degree per frame, one full turn in 12 s
DIST_FPS = 25  # exactly 40 ms per GIF frame
DIST_FRAMES = 300  # 12 s at 25 fps
DIST_WIDTH = WIDTH // 2  # 1280
DIST_HEIGHT = TURNTABLE_HEIGHT // 2  # 561

MODELS = [
    ("OpenVGL", BASE / "outputs/openvgl/scene.ply"),
    ("VGGT-Omega", BASE / "outputs/vggt-omega/scene.ply"),
]
SUMMARIES = [
    BASE / "outputs/openvgl/summary.json",
    BASE / "outputs/vggt-omega/summary.json",
]
VRAM_LOGS = [BASE / "logs/openvgl-vram.csv", BASE / "logs/vggt-vram.csv"]
PLY_PROPERTIES = [
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
]


def load(path):
    """Load every vertex of a binary XYZ+RGB PLY. No subsampling.

    The header must declare exactly ``format binary_little_endian 1.0``
    and the properties float x, float y, float z, uchar red, uchar green,
    uchar blue, in that order. The bounded reader from benchlib still
    applies: header size and vertex count are capped and the body must be
    exactly the size the header promises before any point is read.
    Points stay float32, their native precision in the file.
    """
    path = Path(path)
    with open(path, "rb") as f:
        count, header_bytes = read_ply_header(f)
        f.seek(0)
        lines = f.read(header_bytes).decode("ascii").splitlines()
    expected = (["ply", "format binary_little_endian 1.0",
                 f"element vertex {count}"] + PLY_PROPERTIES
                + ["end_header"])
    if lines != expected:
        raise ValueError(
            f"PLY header in {path.name} is not the exact binary XYZ+RGB "
            f"header this reader accepts: {lines!r}")
    check_ply_body_size(path, count, header_bytes)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    data = np.memmap(path, dtype=dt, mode="r", offset=header_bytes,
                     shape=(count,))
    try:
        pts = np.empty((count, 3), dtype=np.float32)
        pts[:, 0] = data["x"]
        pts[:, 1] = data["y"]
        pts[:, 2] = data["z"]
        rgb = np.empty((count, 3), dtype=np.uint8)
        rgb[:, 0] = data["r"]
        rgb[:, 1] = data["g"]
        rgb[:, 2] = data["b"]
    finally:
        mmap = getattr(data, "_mmap", None)
        del data
        if mmap is not None:
            mmap.close()
    finite = np.isfinite(pts).all(axis=1)
    if not finite.all():
        raise ValueError(f"non-finite points in {path}: {(~finite).sum()}")
    return pts, rgb


def file_record(filepath, **fields):
    """Manifest entry with the file size and SHA-256 of what was written."""
    path = Path(filepath)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return {**fields, "bytes": path.stat().st_size,
            "sha256": digest.hexdigest()}


def _temp_path(path):
    path = Path(path)
    return path.with_name(f".{path.stem}.tmp{path.suffix}")


def _save_image_atomic(image, final):
    """Save a PIL image via a temp name, probe it, then replace."""
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    temp = _temp_path(final)
    try:
        image.save(temp)
        measured = _probe_png(temp)
        os.replace(temp, final)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return measured


def _save_array_atomic(array, final):
    return _save_image_atomic(Image.fromarray(array), final)


def _copy_atomic(source, final):
    final = Path(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    temp = _temp_path(final)
    try:
        shutil.copyfile(source, temp)
        os.replace(temp, final)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _write_manifest(manifest):
    """Write the manifest atomically in media/ and copy it to assets/."""
    OUT.mkdir(parents=True, exist_ok=True)
    final = OUT / "media.manifest.json"
    temp = _temp_path(final)
    try:
        temp.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(temp, final)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    _copy_atomic(final, BASE / "assets" / "media.manifest.json")


def _probe_png(path):
    with Image.open(path) as img:
        if img.format != "PNG":
            raise RuntimeError(f"{path} probed as {img.format}, not PNG")
        return {"codec": "png", "width": img.size[0], "height": img.size[1]}


def banner_entry(path):
    """Manifest entry for the tracked README banner, when present.

    The banner is artwork, not rendered from the PLY outputs, so a
    media regeneration records it beside the rendered outputs instead
    of dropping it from the manifest. Returns None when the banner
    file is absent from the benchmark folder.
    """
    path = Path(path)
    if not path.is_file():
        return None
    measured = _probe_png(path)
    record = file_record(path)
    return {
        "role": "master",
        "lossless": True,
        "codec": measured["codec"],
        "bytes": record["bytes"],
        "sha256": record["sha256"],
        "width": measured["width"],
        "height": measured["height"],
        "tracked_path": "assets/readme-banner.png",
        "committed": True,
        "settings": "brand bible v1.1 Screen banner, double-triangle "
                    "mark and lockup, lossless PNG master",
    }


def _probe_gif(path):
    frames = 0
    duration_ms = 0
    with Image.open(path) as img:
        if img.format != "GIF":
            raise RuntimeError(f"{path} probed as {img.format}, not GIF")
        width, height = img.size
        try:
            while True:
                img.seek(frames)
                duration_ms += int(img.info.get("duration", 0))
                frames += 1
        except EOFError:
            pass
    if frames == 0 or duration_ms == 0:
        raise RuntimeError(f"{path} probed with {frames} frames and "
                           f"{duration_ms} ms duration")
    fps = frames * 1000 / duration_ms
    return {"codec": "gif", "width": width, "height": height,
            "fps": int(fps) if fps == int(fps) else fps,
            "frames": frames, "duration_seconds": duration_ms / 1000}


def _probe_video(path):
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames",
         "-select_streams", "v:0",
         "-show_entries",
         "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,"
         "nb_frames,nb_read_frames,duration:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: "
                           f"{proc.stderr.strip()[-500:]}")
    info = json.loads(proc.stdout)
    stream = info["streams"][0]
    rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    fps = float(Fraction(rate)) if rate else 0.0
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    duration = stream.get("duration") or info.get("format", {}).get(
        "duration")
    return {"codec": stream["codec_name"], "width": stream["width"],
            "height": stream["height"],
            "fps": int(fps) if fps == int(fps) else fps,
            "frames": int(frames),
            "duration_seconds": float(duration)}


def render_panel(pts, rgb, azimuth_deg, elevation_deg, width, height,
                 center, radius, fit=False):
    """Orthographic depth-buffered splat of every point, one pixel each.

    Axis convention: points are rotated about Y by the azimuth, then
    about X by the elevation. Screen x grows with rotated x, screen y
    grows downward against rotated y (v = height/2 - y2*scale), so +y is
    up at elevation 0. Depth grows toward the viewer, so the largest
    depth wins each pixel; at elevation 90 (top view) depth is +y and
    the highest point wins. Returns (image uint8 HxWx3, drawn_count).
    Painter order by depth so the nearest point wins each pixel; no
    point is dropped before rasterizing.
    """
    pts = np.asarray(pts)
    rgb = np.asarray(rgb)
    center = np.asarray(center)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"pts must be a non-empty (n, 3) array, "
                         f"got shape {pts.shape}")
    if rgb.shape != pts.shape:
        raise ValueError(f"rgb shape {rgb.shape} must match pts shape "
                         f"{pts.shape}")
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError(f"center must be three finite values, "
                         f"got {center!r}")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError(f"radius must be positive and finite, "
                         f"got {radius!r}")
    if int(width) != width or int(height) != height or width <= 0 \
            or height <= 0:
        raise ValueError(f"panel size must be positive integers, "
                         f"got {width}x{height}")
    if not (math.isfinite(azimuth_deg) and math.isfinite(elevation_deg)):
        raise ValueError("azimuth and elevation must be finite")
    az = np.float32(np.deg2rad(azimuth_deg))
    el = np.float32(np.deg2rad(elevation_deg))
    p = (pts - center).astype(np.float32, copy=False)
    # rotate about Y (azimuth), then about X (elevation)
    ca, sa = np.cos(az), np.sin(az)
    x = ca * p[:, 0] + sa * p[:, 2]
    z = -sa * p[:, 0] + ca * p[:, 2]
    y = p[:, 1]
    ce, se = np.cos(el), np.sin(el)
    y2 = ce * y - se * z
    depth = se * y + ce * z
    scale = 0.48 * min(width, height) / radius
    if fit:
        # Still image only: fill the panel from the projected extents.
        # Every point still lands inside; the turntable keeps the fixed
        # sphere scale above so its framing never pulses between frames.
        extent_x = float(np.abs(x).max())
        extent_y = float(np.abs(y2).max())
        if not (math.isfinite(extent_x) and math.isfinite(extent_y)) \
                or extent_x <= 0 or extent_y <= 0:
            raise ValueError(
                f"fit extents must be positive and finite, got "
                f"x={extent_x}, y={extent_y}")
        scale = min(0.48 * width / extent_x, 0.48 * height / extent_y)
    u = np.rint(width / 2 + x * scale).astype(np.int64)
    v = np.rint(height / 2 - y2 * scale).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    drawn = int(inside.sum())
    order = np.argsort(depth[inside], kind="stable")  # far first
    idx = (v[inside] * width + u[inside])[order]
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    img.reshape(-1, 3)[idx] = rgb[inside][order]
    return img, drawn


def panel_geometry(pts):
    """Median center and enclosing radius, with degenerate guards."""
    pts = np.asarray(pts)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"pts must be a non-empty (n, 3) array, "
                         f"got shape {pts.shape}")
    if not np.isfinite(pts).all():
        raise ValueError("pts contain non-finite values")
    center = np.median(pts, axis=0).astype(np.float32)
    diff = (pts - center).astype(np.float32, copy=False)
    radius = float(np.sqrt(np.einsum("ij,ij->i", diff, diff).max()))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError(f"panel radius must be positive and finite, "
                         f"got {radius}")
    return center, radius


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def label(img, text):
    """Return the panel with a 56 px white label band added on top.

    The band sits above the panel, so no point is occluded: the result
    is LABEL_BAND px taller than the panel it labels.
    """
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"panel must be HxWx3, got shape {img.shape}")
    height, width = img.shape[:2]
    pil = Image.new("RGB", (width, height + LABEL_BAND), (255, 255, 255))
    pil.paste(Image.fromarray(img), (0, LABEL_BAND))
    d = ImageDraw.Draw(pil)
    font = _font(28)
    box = d.textbbox((0, 0), text, font=font)
    y = (LABEL_BAND - (box[3] - box[1])) // 2 - box[1]
    d.text((8, y), text, fill=(0, 0, 0), font=font)
    return np.asarray(pil)


def _validate_pair(name, values, ymax):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be exactly two values")
    try:
        values = list(values)
    except TypeError:
        raise ValueError(f"{name} must be exactly two values") from None
    if len(values) != 2:
        raise ValueError(f"{name} must be exactly two values, "
                         f"got {len(values)}")
    checked = []
    for value in values:
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} value {value!r} is not a "
                             f"number") from None
        if not math.isfinite(value) or not 0 <= value <= ymax:
            raise ValueError(f"{name} value {value} is outside "
                             f"0..{ymax}")
        checked.append(value)
    return tuple(checked)


def make_chart(path, memory_mib, seconds, inference_seconds=None):
    """2560x972 lossless PNG bar chart, drawn directly with Pillow.

    memory_mib and seconds are (OpenVGL, VGGT-Omega) pairs: whole-card
    peak memory and load + inference seconds. inference_seconds, when
    given, is the matching inference-only pair shown as an on-chart
    note. No matplotlib: the recorded environment pairs a matplotlib
    that predates NumPy 2 with NumPy 2, and its layout code crashes.
    """
    memory_mib = _validate_pair("memory_mib", memory_mib, 18500)
    seconds = _validate_pair("seconds", seconds, 35.0)
    if inference_seconds is not None:
        inference_seconds = _validate_pair(
            "inference_seconds", inference_seconds, math.inf)
    width, height = WIDTH, CHART_HEIGHT
    img = Image.new("RGB", (width, height), (247, 238, 220))
    d = ImageDraw.Draw(img)
    title_f, label_f, value_f = _font(38), _font(34), _font(38)
    tick_f, note_f = _font(30), _font(30)
    panels = [
        ("Sampled peak card memory, 54 frames (lower is better)",
         "Whole-card sampled peak, 1 s sampler (MiB)", memory_mib, 18500, "{:,.0f}",
         (16380, "card limit 16,380 MiB")),
        ("Load + inference time, 54 frames (lower is better)",
         "Seconds", seconds, 35.0, "{:,.1f}", None),
    ]
    # Brand bible v1.1 Paper tokens: Deep Rust and Muted on
    # Warm Paper. Value labels are Warm Paper (8.15:1 and
    # 5.93:1); the limit line is Signal, signal only.
    colors = [(123, 46, 5), (117, 84, 51)]
    names = ["OpenVGL", "VGGT-Omega"]
    for i, (title, ylabel, values, ymax, fmt, limit) in enumerate(panels):
        x0 = 150 + i * (width // 2)
        x1 = x0 + width // 2 - 270
        top, bottom = 150, height - 172
        d.text(((x0 + x1) // 2, 55), title, fill=(57, 34, 15),
               font=title_f, anchor="ma")
        d.text((x0, 105), ylabel, fill=(117, 84, 51), font=label_f)
        for tick in (0, ymax / 2, ymax):
            ty = bottom - (bottom - top) * tick / ymax
            d.line([x0, ty, x1, ty], fill=(229, 212, 181), width=2)
            d.text((x0 - 12, ty), fmt.format(tick), fill=(117, 84, 51),
                   font=tick_f, anchor="rm")
        d.line([x0, bottom, x1, bottom], fill=(57, 34, 15), width=3)
        d.line([x0, top, x0, bottom], fill=(57, 34, 15), width=3)
        if limit is not None:
            ly = bottom - (bottom - top) * limit[0] / ymax
            for x in range(x0, x1, 28):
                d.line([x, ly, min(x + 16, x1), ly], fill=(201, 75, 50),
                       width=3)
            d.text((x0 + 8, ly - 48), limit[1], fill=(201, 75, 50),
                   font=label_f)
        slot = (x1 - x0) // 2
        for j, (name, value) in enumerate(zip(names, values)):
            bx0 = x0 + j * slot + slot // 4
            bx1 = x0 + (j + 1) * slot - slot // 4
            by = bottom - (bottom - top) * value / ymax
            d.rectangle([bx0, by, bx1, bottom], fill=colors[j])
            if bottom - by >= 70:
                d.text(((bx0 + bx1) // 2, by + 16), fmt.format(value),
                       fill=(247, 238, 220), font=value_f, anchor="ma")
            else:
                d.text(((bx0 + bx1) // 2, by - 52), fmt.format(value),
                       fill=(57, 34, 15), font=value_f, anchor="ma")
            d.text(((bx0 + bx1) // 2, bottom + 18), name,
                   fill=(57, 34, 15), font=label_f, anchor="ma")
        if i == 1 and inference_seconds is not None:
            note = (f"inference only: OpenVGL "
                    f"{inference_seconds[0]:.1f} s, VGGT-Omega "
                    f"{inference_seconds[1]:.1f} s")
            d.text(((x0 + x1) // 2, bottom + 78), note, fill=(117, 84, 51),
                   font=note_f, anchor="ma")
    _save_image_atomic(img, path)
    return path


def read_vram_peak(path):
    """Whole-card peak memory in MiB: max used_mib in a sampler log."""
    path = Path(path)
    values = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "used_mib" not in reader.fieldnames:
            raise ValueError(f"{path} has no used_mib column")
        for row in reader:
            try:
                value = float(row["used_mib"])
            except (TypeError, ValueError):
                raise ValueError(
                    f"{path} has a non-numeric used_mib value: "
                    f"{row['used_mib']!r}") from None
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{path} has an invalid used_mib "
                                 f"value: {value}")
            values.append(value)
    if not values:
        raise ValueError(f"{path} has no memory samples")
    peak = max(values)
    return int(peak) if peak == int(peak) else peak


def chart_seconds(openvgl_summary, vggt_summary):
    """Like-for-like load + inference seconds from the summaries.

    Returns ((OpenVGL total, VGGT-Omega total),
    (OpenVGL inference only, VGGT-Omega inference only)). OpenVGL
    records load and load + inference, so its inference-only time is
    the difference; VGGT-Omega records load and inference separately.
    """
    try:
        ov_load = float(openvgl_summary["load_seconds"])
        ov_total = float(
            openvgl_summary["model_load_and_inference_seconds"])
        vg_load = float(vggt_summary["model_load_seconds"])
        vg_inference = float(vggt_summary["inference_seconds"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"summary is missing a timing field: {exc}") \
            from None
    ov_inference = ov_total - ov_load
    vg_total = vg_load + vg_inference
    for name, value in [("OpenVGL load", ov_load),
                        ("OpenVGL load + inference", ov_total),
                        ("OpenVGL inference", ov_inference),
                        ("VGGT-Omega load", vg_load),
                        ("VGGT-Omega inference", vg_inference),
                        ("VGGT-Omega load + inference", vg_total)]:
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} seconds value is invalid: {value}")
    return (ov_total, vg_total), (ov_inference, vg_inference)


def _run_checked(argv, what):
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{what} failed: "
                           f"{proc.stderr.strip()[-500:]}")
    return proc


def validate_inputs():
    """Check every input before anything is rendered.

    PLY files, summaries, and video memory logs must exist and parse,
    the chart values must be in range, and ffmpeg/ffprobe must be
    present with an ffv1 encoder. Returns the measured chart inputs
    and the ffmpeg version line for the manifest.
    """
    for name, path in MODELS:
        if not path.is_file():
            raise FileNotFoundError(f"{name} PLY missing: {path}")
    summaries = []
    for path in SUMMARIES:
        if not path.is_file():
            raise FileNotFoundError(f"summary missing: {path}")
        summaries.append(json.loads(path.read_text()))
    for path in VRAM_LOGS:
        if not path.is_file():
            raise FileNotFoundError(f"video memory log missing: {path}")
    memory_mib = tuple(read_vram_peak(path) for path in VRAM_LOGS)
    seconds, inference_seconds = chart_seconds(summaries[0], summaries[1])
    _validate_pair("memory_mib", memory_mib, 18500)
    _validate_pair("seconds", seconds, 35.0)
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} not found on PATH")
    version = _run_checked(["ffmpeg", "-version"], "ffmpeg -version")
    ffmpeg_version = version.stdout.splitlines()[0].strip()
    encoders = _run_checked(["ffmpeg", "-hide_banner", "-encoders"],
                            "ffmpeg -encoders")
    if not re.search(r"\bffv1\b", encoders.stdout):
        raise RuntimeError("ffmpeg has no ffv1 encoder")
    return {"memory_mib": memory_mib, "seconds": seconds,
            "inference_seconds": inference_seconds,
            "ffmpeg_version": ffmpeg_version}


def _require_drawn(name, drawn, source, context):
    if drawn != source:
        raise RuntimeError(f"{name} {context}: drew {drawn} of "
                           f"{source} points")


def _relative(path):
    try:
        return Path(path).relative_to(BASE).as_posix()
    except ValueError:
        return Path(path).name


def main():
    inputs = validate_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    (BASE / "assets").mkdir(parents=True, exist_ok=True)
    (BASE / "results").mkdir(parents=True, exist_ok=True)

    clouds = []
    for name, path in MODELS:
        pts, rgb = load(path)
        center, radius = panel_geometry(pts)
        clouds.append((name, path, pts, rgb, center, radius))

    manifest = {"representation": "point cloud",
                "ffmpeg_version": inputs["ffmpeg_version"],
                "models": {}, "outputs": {}}
    drawn_min = {}
    for name, path, pts, rgb, center, radius in clouds:
        manifest["models"][name] = {
            "source_points": int(len(pts)),
            "drawn_points": None,
            "source": file_record(path, path=_relative(path),
                                  points=int(len(pts))),
        }

    def record(output, entry, per_model_drawn):
        for model, drawn in per_model_drawn.items():
            drawn_min[model] = min(drawn, drawn_min.get(model, drawn))
            manifest["models"][model]["drawn_points"] = drawn_min[model]
        manifest["outputs"][output] = entry
        _write_manifest(manifest)

    # Hero: top view (elevation 90), 2560x1036 lossless PNG master.
    panels = []
    hero_drawn = {}
    for name, path, pts, rgb, center, radius in clouds:
        img, drawn = render_panel(pts, rgb, 0, 90, WIDTH // 2,
                                  HERO_PANEL_HEIGHT, center, radius,
                                  fit=True)
        _require_drawn(name, drawn, len(pts), "hero")
        hero_drawn[name] = drawn
        panels.append(label(
            img, f"{name} - all {len(pts):,} points, top view"))
    hero = OUT / "hero.png"
    measured = _save_array_atomic(np.hstack(panels), hero)
    _copy_atomic(hero, BASE / "assets" / "hero.png")
    record("hero.png", file_record(
        hero, role="master", lossless=True, **measured,
        path=_relative(hero), tracked_path="assets/hero.png",
        committed=True,
        settings="top view elevation 90, fit to panel, every point, "
                 "real colors, 56 px label band over 980 px panel",
        drawn_points=hero_drawn), hero_drawn)
    print("hero.png:", ", ".join(
        f"{name} drew {drawn:,}/{len(pts):,}"
        for (name, path, pts, rgb, center, radius), drawn
        in zip(clouds, hero_drawn.values())))

    # Previews: per model, top and front views side by side.
    for name, path, pts, rgb, center, radius in clouds:
        slug = name.lower()
        filename = f"preview-{slug}.png"
        panels = []
        preview_drawn = {}
        for view, elevation in (("top view", 90), ("front view", 0)):
            img, drawn = render_panel(pts, rgb, 0, elevation,
                                      WIDTH // 2, HERO_PANEL_HEIGHT,
                                      center, radius, fit=True)
            _require_drawn(name, drawn, len(pts), filename)
            preview_drawn[name] = min(drawn,
                                      preview_drawn.get(name, drawn))
            panels.append(label(
                img, f"{name} - all {len(pts):,} points, {view}"))
        preview = OUT / filename
        measured = _save_array_atomic(np.hstack(panels), preview)
        _copy_atomic(preview, BASE / "results" / filename)
        record(filename, file_record(
            preview, role="master", lossless=True, **measured,
            path=_relative(preview),
            tracked_path=f"results/{filename}", committed=True,
            settings="top view elevation 90 and front view elevation "
                     "0, fit to panel, every point, real colors, "
                     "56 px label band over 980 px panel",
            drawn_points=preview_drawn), preview_drawn)
        print(f"{filename}: {name} drew "
              f"{preview_drawn[name]:,}/{len(pts):,}")

    # Turntable master: FFV1 lossless, 30 fps, every point every frame.
    master = OUT / "turntable.master.mkv"
    master_temp = _temp_path(master)
    master_log = master_temp.with_suffix(".log")
    master_drawn = {}
    with open(master_log, "wb") as log:
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-nostats", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{WIDTH}x{TURNTABLE_HEIGHT}", "-r", str(FPS),
             "-i", "-", "-c:v", "ffv1", "-level", "3",
             "-pix_fmt", "gbrp", "-slices", "24", "-slicecrc", "1",
             str(master_temp)],
            stdin=subprocess.PIPE, stderr=log)
        try:
            for k in range(FRAMES):
                panels = []
                for name, path, pts, rgb, center, radius in clouds:
                    img, drawn = render_panel(
                        pts, rgb, k, 20, WIDTH // 2,
                        TURNTABLE_PANEL_HEIGHT, center, radius)
                    _require_drawn(name, drawn, len(pts),
                                   f"turntable frame {k}")
                    master_drawn[name] = min(
                        drawn, master_drawn.get(name, drawn))
                    panels.append(label(
                        img, f"{name} - all {len(pts):,} points"))
                proc.stdin.write(np.hstack(panels).tobytes())
                if k % 30 == 0:
                    print("frame", k)
            proc.stdin.close()
        except BrokenPipeError as exc:
            proc.kill()
            proc.wait()
            log.flush()
            tail = master_log.read_text(errors="replace")[-2000:]
            master_temp.unlink(missing_ok=True)
            master_log.unlink(missing_ok=True)
            raise RuntimeError(
                f"FFV1 master encode broke the pipe: {tail}") from exc
        except BaseException:
            proc.kill()
            proc.wait()
            master_temp.unlink(missing_ok=True)
            master_log.unlink(missing_ok=True)
            raise
        returncode = proc.wait()
    if returncode != 0:
        tail = master_log.read_text(errors="replace")[-2000:]
        master_temp.unlink(missing_ok=True)
        master_log.unlink(missing_ok=True)
        raise RuntimeError(f"FFV1 master encode failed: {tail}")
    master_log.unlink(missing_ok=True)
    measured = _probe_video(master_temp)
    os.replace(master_temp, master)
    record("turntable.master.mkv", file_record(
        master, role="master", lossless=True, **measured,
        path=_relative(master), committed=False,
        settings="ffv1 level 3, gbrp, slices 24, slicecrc 1, "
                 "elevation 20, one degree per frame, every point, "
                 "real colors, 56 px label band over 1066 px panel",
        drawn_points=master_drawn,
        note="not committed: about 128 MB, over the 100 MB hosting "
             "file limit; generated beside the distribution copy in "
             "media/ by scripts/make_media.py"),
        master_drawn)
    print("turntable.master.mkv:", ", ".join(
        f"{name} drew {drawn:,}/{len(pts):,} per frame"
        for (name, path, pts, rgb, center, radius), drawn
        in zip(clouds, master_drawn.values())))

    # Labeled lossy distribution copy for the README (GIF palette).
    dist = OUT / "turntable.distribution.gif"
    dist_temp = _temp_path(dist)
    dist_filter = (
        f"fps={DIST_FPS},scale={DIST_WIDTH}:{DIST_HEIGHT}:flags=lanczos,"
        "split[a][b];[a]palettegen=max_colors=256[p];"
        "[b][p]paletteuse=dither=none")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-nostats", "-loglevel", "error",
         "-i", str(master), "-vf", dist_filter, str(dist_temp)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        dist_temp.unlink(missing_ok=True)
        raise RuntimeError(
            f"GIF distribution encode failed: {proc.stderr[-2000:]}")
    measured = _probe_gif(dist_temp)
    os.replace(dist_temp, dist)
    _copy_atomic(dist, BASE / "assets" / "turntable.distribution.gif")
    record("turntable.distribution.gif", file_record(
        dist, role="distribution", lossless=False, **measured,
        path=_relative(dist),
        tracked_path="assets/turntable.distribution.gif",
        committed=True,
        settings=f"fps={DIST_FPS}, scale={DIST_WIDTH}:{DIST_HEIGHT} "
                 "lanczos, palettegen max_colors=256, paletteuse "
                 "dither=none, from turntable.master.mkv",
        drawn_points=master_drawn,
        note="labeled lossy distribution copy for the README only; "
             "judge quality from turntable.master.mkv"),
        master_drawn)
    print(f"turntable.distribution.gif: {measured['frames']} frames "
          f"at {measured['fps']} fps from the lossless master")

    # Memory and speed chart from the logs and summaries, 2560 px wide.
    chart = OUT / "memory-chart.png"
    make_chart(chart, inputs["memory_mib"], inputs["seconds"],
               inputs["inference_seconds"])
    measured = _probe_png(chart)
    _copy_atomic(chart, BASE / "assets" / "memory-chart.png")
    manifest["chart"] = {
        "memory_mib": list(inputs["memory_mib"]),
        "load_plus_inference_seconds": list(inputs["seconds"]),
        "inference_only_seconds": list(inputs["inference_seconds"]),
        "sources": [_relative(path) for path in VRAM_LOGS + SUMMARIES],
    }
    record("memory-chart.png", file_record(
        chart, role="master", lossless=True, **measured,
        path=_relative(chart), tracked_path="assets/memory-chart.png",
        committed=True,
        settings="whole-card peak memory from logs/openvgl-vram.csv "
                 "and logs/vggt-vram.csv (max used_mib); load + "
                 "inference seconds from the summary files, "
                 "inference-only note on chart"),
        {})
    print("memory-chart.png: memory MiB", inputs["memory_mib"],
          "load + inference seconds", inputs["seconds"])
    # Tracked banner artwork: record it so regeneration keeps the
    # manifest complete beside the rendered outputs.
    banner = banner_entry(BASE / "assets" / "readme-banner.png")
    if banner is not None:
        manifest["outputs"]["readme-banner.png"] = banner
        _write_manifest(manifest)
        print("readme-banner.png: recorded", banner["bytes"], "bytes")
    print("media done", json.dumps(manifest["models"]))


if __name__ == "__main__":
    main()
