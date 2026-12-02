import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("EPISODE_VISION", "mock")
os.environ.setdefault("EPISODE_JOBS_DIR", tempfile.mkdtemp(prefix="episode-jobs-"))
os.environ.setdefault("EPISODE_RATE_PER_MIN", "1000")
os.environ.setdefault("EPISODE_DETECTOR_ISSUES", "all")   # tests exercise every detector as an issue source
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory) -> Path:
    from app import synth
    return synth.make_default(tmp_path_factory.mktemp("synth"))


@pytest.fixture(scope="session")
def long_video(sample_video, tmp_path_factory) -> Path:
    """The 22 s synthetic episode repeated 4 times (88 s), long enough for several review windows."""
    import subprocess
    out = tmp_path_factory.mktemp("long") / "long.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-stream_loop", "3", "-i", str(sample_video), "-c", "copy", str(out)],
                   check=True, timeout=120)
    return out
