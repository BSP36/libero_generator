"""Turn accepted demonstrations (the npz files of scripts/make_demos.py) into videos: the front and the wrist camera side by
side, with the language instruction as a caption.

  docker/run_sim.sh python scripts/demo_video.py /work/demos/microwave_mug_to_plate   # every DIR/npz/*.npz
  python scripts/demo_video.py <demonstration.npz>                                    # one file

One <episode>.mp4 (or .gif with --format gif) per demonstration, in --out (default: `video/` beside `npz/`). The images are
shown as stored (20 Hz), enlarged by --scale. mp4 needs imageio and imageio-ffmpeg, gif only Pillow.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/: the shared helper _repo
import _repo  # noqa: E402

FPS = 20                # the control rate of a demonstration whose meta names none (one control step = 0.05 s)
GAP = 8                 # pixels between the two views and around them
LABELS = ("front camera", "wrist camera")


def find_npz(path: Path) -> list[Path]:
    """The demonstration files a path names: the file itself, DIR/npz/*.npz for an output directory of make_demos.py, or
    the npz files directly inside a directory."""
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted((path / "npz").glob("*.npz")) if (path / "npz").is_dir() else []
        return files or sorted(path.glob("*.npz"))
    return []


def default_out(first: Path) -> Path:
    """`video/` beside the `npz/` directory the files lie in, else `video/` beside the files."""
    return first.parent.parent / "video" if first.parent.name == "npz" else first.parent / "video"


def instruction_of(z) -> str:
    """The language instruction stored in the npz's `meta` JSON; empty when there is none."""
    if "meta" not in z.files:
        return ""
    try:
        return str(json.loads(str(z["meta"])).get("instruction") or "")
    except (ValueError, AttributeError):
        return ""


def rate_of(npz: Path) -> int:
    """The control rate the demonstration was made at (`control_freq` in the npz's `meta` JSON), else FPS."""
    try:
        with np.load(npz, allow_pickle=False) as z:
            return int(json.loads(str(z["meta"])).get("control_freq") or FPS) if "meta" in z.files else FPS
    except (ValueError, AttributeError, TypeError, OSError):
        return FPS


def frames_of(npz: Path, scale: int | None = None, caption: bool = True) -> tuple[list[np.ndarray], str]:
    """The frames of one demonstration as (H, W, 3) uint8 arrays with even H and W, and its instruction. Each frame holds
    the front view on the left and the wrist view on the right, their labels above them and, with `caption`, the
    instruction below."""
    from PIL import Image, ImageDraw, ImageFont
    with np.load(npz, allow_pickle=False) as z:
        missing = [k for k in ("front", "wrist") if k not in z.files]
        if missing:
            raise ValueError(f"{npz}: no `{'`, `'.join(missing)}` array: not a demonstration npz of scripts/make_demos.py")
        front, wrist = np.asarray(z["front"]), np.asarray(z["wrist"])
        text = instruction_of(z)
    if front.ndim != 4 or front.shape[-1] != 3 or wrist.shape != front.shape or len(front) == 0:
        raise ValueError(f"{npz}: `front` {front.shape} and `wrist` {wrist.shape} are not two equal (T, H, W, 3) image stacks")
    T, h, w = front.shape[:3]
    scale = max(1, 384 // max(h, w)) if scale is None else scale
    H, W = h * scale, w * scale
    font = ImageFont.load_default()
    line_h = font.getbbox("Ag")[3] + 4
    width = 3 * GAP + 2 * W
    lines = textwrap.wrap(text, max(int((width - 2 * GAP) / max(font.getlength("m"), 1.0)), 10)) if caption and text else []
    top = GAP + line_h
    height = top + H + GAP + (len(lines) * line_h + GAP if lines else 0)
    width += width % 2; height += height % 2                      # even sizes: required by the usual mp4 pixel format
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, label in enumerate(LABELS):
        draw.text((GAP + i * (W + GAP), GAP // 2), label, fill=(60, 60, 60), font=font)
    for i, line in enumerate(lines):
        draw.text((GAP, top + H + GAP + i * line_h), line, fill=(0, 0, 0), font=font)
    base = np.asarray(canvas, dtype=np.uint8)
    out = []
    for t in range(T):
        f = base.copy()
        for i, img in enumerate((front[t], wrist[t])):
            big = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)     # nearest neighbour, orientation as stored
            x0 = GAP + i * (W + GAP)
            f[top:top + H, x0:x0 + W] = big
        out.append(f)
    return out, text


def have_ffmpeg() -> bool:
    try:
        import imageio.v2  # noqa: F401
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        return False
    return True


def write_video(frames: list[np.ndarray], path: Path, fmt: str, fps: int = FPS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "gif":
        from PIL import Image
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(round(1000 / fps)), loop=0)
        return
    if not have_ffmpeg():
        raise RuntimeError("mp4 needs the packages imageio and imageio-ffmpeg (both are in the simulation image; on a host: "
                           "pip install imageio imageio-ffmpeg); or use --format gif, which needs only Pillow")
    import imageio.v2 as iio
    with iio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=2) as wr:
        for f in frames:
            wr.append_data(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write one video per accepted demonstration npz: front and wrist camera side by "
                                             "side, the instruction as a caption.",
                                 epilog="The images are shown upright, as they are stored. Inside docker/run_sim.sh give "
                                        "container paths (/work/<x> is <workspace>/<x> on the host).")
    ap.add_argument("path", help="a demonstration npz, the --out directory of scripts/make_demos.py (its npz/ is read), or a "
                                 "directory of npz files")
    ap.add_argument("--out", default=None, help="directory for the videos (default: video/ beside the npz/ directory, or "
                                                "beside the file)")
    ap.add_argument("--format", choices=("mp4", "gif"), default=None, help="default: mp4 when imageio-ffmpeg is installed, "
                                                                           "else gif")
    ap.add_argument("--scale", type=int, default=None, help="integer enlargement of the stored images (default: to about 384 pixels, "
                    "3 for 128 x 128 images, 1 for 256 x 256)")
    ap.add_argument("--fps", type=int, default=None, help=f"frames per second (default: the control rate of the demonstration, "
                    f"which is {FPS} unless it was made with another --control-freq)")
    ap.add_argument("--no-caption", action="store_true", help="do not print the instruction below the images")
    a = ap.parse_args(argv)
    if (a.scale is not None and a.scale < 1) or (a.fps is not None and a.fps < 1):
        print("refused: --scale and --fps must be at least 1", file=sys.stderr)
        return 2
    src = Path(a.path)
    files = find_npz(src)
    if not files:
        print(f"refused: {src}: no demonstration npz found (give an npz file, the --out directory of scripts/make_demos.py, or "
              f"a directory of npz files)", file=sys.stderr)
        return 2
    fmt = a.format or ("mp4" if have_ffmpeg() else "gif")
    if a.format is None and fmt == "gif":
        print("note: imageio-ffmpeg is not installed: writing gif (use the simulation image, or pip install imageio "
              "imageio-ffmpeg, for mp4)", file=sys.stderr)
    out = Path(a.out) if a.out else default_out(files[0])
    try:
        out = _repo.output_path(out)
    except _repo.OutputPathError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    bad = 0
    for f in files:
        try:
            frames, text = frames_of(f, a.scale, not a.no_caption)
            dst = out / f"{f.stem}.{fmt}"
            fps = a.fps or rate_of(f)
            write_video(frames, dst, fmt, fps)
        except (ValueError, RuntimeError, OSError) as e:
            print(f"failed: {f.name}: {e}", file=sys.stderr)
            bad += 1
            continue
        h, w = frames[0].shape[:2]
        print(f"{dst}  {len(frames)} frames, {w} x {h}, {fps} fps" + (f'  "{text}"' if text else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
