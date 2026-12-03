"""Project-wide paths and modelling constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "data.csv"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
VISUALS_DIR = ROOT / "visuals"

FEATURES = ["Total_Spend", "Frequency", "Recency"]

RANDOM_STATE = 42
N_INIT = 10
K_RANGE = range(2, 11)

# Alternative solution profiled next to the silhouette-selected K.
ALTERNATIVE_K = 4

# A customer who has not purchased for more than this many days (measured
# from the day after the last invoice in the data) counts as lapsed.
LAPSED_RECENCY_DAYS = 90
