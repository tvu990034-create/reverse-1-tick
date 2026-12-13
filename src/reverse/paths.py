from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
MANIFESTS = DATA / "manifests"
EXPERIMENTS = ROOT / "experiments"
REPORTS = EXPERIMENTS / "reports"


def ensure_dirs() -> None:
    for path in (RAW, MANIFESTS, REPORTS):
        path.mkdir(parents=True, exist_ok=True)
