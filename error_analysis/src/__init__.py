"""CS5489 Model Error Analysis & Visualization package."""
from pathlib import Path

EA_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EA_ROOT.parent
WORKSPACE_ROOT = REPO_ROOT.parent
ARCHIVE_PATH = WORKSPACE_ROOT / "AIGC Detection Dataset 2026.zip"

CACHE_DIR = EA_ROOT / "cache"
PROB_CACHE_DIR = CACHE_DIR / "probability_maps"
MASK_CACHE_DIR = CACHE_DIR / "predicted_masks"
REPORTS_DIR = EA_ROOT / "reports"
