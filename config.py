"""
Central configuration for the Yelp GNN recommendation project.

Paths and training defaults live here so modules stay free of hard-coded
magic numbers. Override via CLI flags in train.py when experimenting.

Dataset files are resolved automatically via Kaggle Hub (see
``src.download_data``); no local ``archive/`` folder is required.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Kaggle dataset slug used by src.download_data
KAGGLE_DATASET = "yelp-dataset/yelp-dataset"

# ---------------------------------------------------------------------------
# Data sampling (full Yelp dump is multi-GB; subsample for local runs)
# ---------------------------------------------------------------------------
# Keep only businesses in these cities (empty list = no city filter).
CITY_FILTER: list[str] = ["Philadelphia", "Tampa", "Tucson"]

# Maximum number of review edges to load. None = load all matching reviews.
MAX_REVIEWS: int | None = 100_000

# Minimum reviews a user/business must have to stay in the graph.
MIN_USER_REVIEWS = 3
MIN_BUSINESS_REVIEWS = 3

# Positive interaction threshold (stars >= this count as an edge).
MIN_RATING = 4.0

# ---------------------------------------------------------------------------
# Graph / model
# ---------------------------------------------------------------------------
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.2

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED = 42
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 2048
NEG_RATIO = 1  # negative samples per positive edge
TEST_RATIO = 0.2
VAL_RATIO = 0.1
DEVICE = "cpu"  # set to "cuda" when a GPU is available

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
K = 10  # Precision@K / Recall@K
EVAL_NEG_RATIO = 99  # negatives per positive for ranking metrics
