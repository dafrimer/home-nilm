"""Tests use a made-up house and never your own data."""
import os
import tempfile
from pathlib import Path

os.environ["NILM_HOUSE"] = str(Path(__file__).parent / "house.toml")
os.environ["NILM_DATA"] = tempfile.mkdtemp(prefix="nilm-test-")
