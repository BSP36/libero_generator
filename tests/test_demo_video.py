"""scripts/demo_video.py: videos from demonstration npz files (no simulator needed)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import demo_video as DV  # noqa: E402

pytest.importorskip("PIL")
INSTRUCTION = "put the soup can between the two bowls"


def _npz(path: Path, T: int = 6, instruction: str = INSTRUCTION) -> Path:
    """A demonstration npz with the keys the viewer reads. The front image has a red top-left and a green bottom-right
    quadrant, the wrist image a blue top-left one, and frame t has the value 10 * t in the remaining pixels."""
    front = np.zeros((T, 128, 128, 3), np.uint8); wrist = np.zeros((T, 128, 128, 3), np.uint8)
    for t in range(T):
        front[t] = 10 * t; wrist[t] = 10 * t
    front[:, :64, :64] = (255, 0, 0); front[:, 64:, 64:] = (0, 255, 0); wrist[:, :64, :64] = (0, 0, 255)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, front=front, wrist=wrist, action=np.zeros((T, 7), np.float32),
                        meta=np.array(json.dumps(dict(instruction=instruction))))
    return path


def test_frames_keep_the_stored_orientation_and_put_front_left_of_wrist(tmp_path):
    frames, text = DV.frames_of(_npz(tmp_path / "npz" / "RU-T-0001-0000.npz"), scale=2)
    assert text == INSTRUCTION and len(frames) == 6
    f = frames[3]; h, w = f.shape[:2]
    assert f.dtype == np.uint8 and f.shape[2] == 3 and h % 2 == 0 and w % 2 == 0 and w >= 2 * 256
    red = np.argwhere((f == (255, 0, 0)).all(axis=2)); green = np.argwhere((f == (0, 255, 0)).all(axis=2))
    blue = np.argwhere((f == (0, 0, 255)).all(axis=2))
    assert len(red) == len(green) == len(blue) == 128 * 128                        # each quadrant enlarged by 2, nothing resampled
    assert red[:, 0].max() < green[:, 0].min() and red[:, 1].max() < green[:, 1].min()     # red above and left of green: not turned
    assert green[:, 1].max() < blue[:, 1].min()                                    # the wrist view is the right one
    assert red[:, 0].min() == blue[:, 0].min()                                     # both views start on the same row
    assert (frames[0] != frames[5]).any() and (frames[5][red[0][0] + 200, red[0][1]] == 50).all()   # frame t shows image t
    plain, _ = DV.frames_of(tmp_path / "npz" / "RU-T-0001-0000.npz", scale=2, caption=False)
    assert plain[0].shape[0] < h                                                    # the caption adds rows below the images


def test_gif_of_a_demos_directory_and_of_one_file(tmp_path, capsys):
    from PIL import Image
    out = tmp_path / "demos"
    for i in range(2):
        _npz(out / "npz" / f"RU-T-0001-000{i}.npz", T=4 + i)
    assert DV.find_npz(out) == sorted((out / "npz").glob("*.npz")) and DV.default_out(out / "npz" / "x.npz") == out / "video"
    assert DV.main([str(out), "--format", "gif"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and "4 frames" in lines[0] and "5 frames" in lines[1] and INSTRUCTION in lines[0]
    with Image.open(out / "video" / "RU-T-0001-0001.gif") as im:
        assert im.n_frames == 5 and im.info["duration"] == 50 and im.size[0] >= 2 * 384
    one = _npz(tmp_path / "single" / "a.npz", instruction="")
    assert DV.main([str(one), "--format", "gif", "--out", str(tmp_path / "v"), "--scale", "1", "--fps", "10"]) == 0
    with Image.open(tmp_path / "v" / "a.gif") as im:
        assert im.n_frames == 6 and im.info["duration"] == 100 and im.size[0] < 2 * 384


def test_bad_inputs_are_one_line_refusals(tmp_path, capsys):
    assert DV.main([str(tmp_path / "nowhere")]) == 2 and "no demonstration npz found" in capsys.readouterr().err
    (tmp_path / "empty").mkdir()
    assert DV.main([str(tmp_path / "empty")]) == 2 and "no demonstration npz found" in capsys.readouterr().err
    other = tmp_path / "other.npz"; np.savez(other, init_state=np.zeros(3))
    assert DV.main([str(other), "--format", "gif"]) == 1
    err = capsys.readouterr().err
    assert "failed: other.npz" in err and "not a demonstration npz" in err and "Traceback" not in err
    assert DV.main([str(other), "--scale", "0"]) == 2 and "at least 1" in capsys.readouterr().err


def test_mp4_when_ffmpeg_is_installed(tmp_path, capsys):
    pytest.importorskip("imageio_ffmpeg")
    import imageio.v2 as iio
    f = _npz(tmp_path / "npz" / "RU-T-0001-0000.npz", T=8)
    assert DV.have_ffmpeg() and DV.main([str(f)]) == 0                             # mp4 is the default with ffmpeg
    dst = tmp_path / "video" / "RU-T-0001-0000.mp4"
    assert dst.stat().st_size > 500 and "8 frames" in capsys.readouterr().out
    with iio.get_reader(dst) as rd:
        frames = [fr for fr in rd]
    assert len(frames) == 8 and frames[0].shape[1] >= 2 * 384
    r, g, b = [int(v) for v in frames[0][30:60, 30:60].reshape(-1, 3).mean(axis=0)]
    assert r > 200 and g < 60 and b < 60                                            # the red quadrant is at the top left


def test_mp4_without_ffmpeg_says_what_to_install(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(DV, "have_ffmpeg", lambda: False)
    f = _npz(tmp_path / "npz" / "RU-T-0001-0000.npz")
    assert DV.main([str(f), "--format", "mp4"]) == 1 and "imageio-ffmpeg" in capsys.readouterr().err
    assert DV.main([str(f)]) == 0                                                   # no format given: falls back to gif
    cap = capsys.readouterr()
    assert "writing gif" in cap.err and (tmp_path / "video" / "RU-T-0001-0000.gif").is_file()


def test_the_frame_rate_is_the_control_rate_of_the_demonstration(tmp_path):
    """A demonstration made at another control rate plays at that rate; without the entry, and with a broken meta, at 20."""
    import demo_video as DV
    img = np.zeros((2, 8, 8, 3), np.uint8)
    for name, meta in (("a", dict(control_freq=10)), ("b", dict(instruction="x")), ("c", None)):
        kw = {} if meta is None else dict(meta=np.array(json.dumps(meta)))
        np.savez(tmp_path / f"{name}.npz", front=img, wrist=img, **kw)
    np.savez(tmp_path / "d.npz", front=img, wrist=img, meta=np.array("not json"))
    assert [DV.rate_of(tmp_path / f"{n}.npz") for n in "abcd"] == [10, 20, 20, 20]
