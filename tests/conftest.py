"""Test set-up shared by every test file."""
import os

# The tests write into pytest's temporary directories. Inside the simulation image those are on a temporary filesystem, which
# the tools refuse as an output directory (scripts/_repo.output_path): the tests may write there.
os.environ.setdefault("LG_ALLOW_CONTAINER_OUT", "1")
