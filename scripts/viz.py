"""CLI for libero_generator.viz.episode (analysis video, side-by-side, plan figure, diversity overlay). Needs matplotlib,
imageio and imageio-ffmpeg: all are in the simulation image (docker/run_sim.sh python scripts/viz.py /work/runs/<tag>/<episode>);
on a host, `pip install matplotlib imageio imageio-ffmpeg`. The checkout's src/ is put on sys.path."""
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # scripts/: the shared helper _repo
import _repo  # noqa: E402,F401  (src/ and vendor/ on sys.path)

if __name__ == "__main__":
    from libero_generator.viz.episode import main
    main()
