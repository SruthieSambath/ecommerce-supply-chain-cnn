"""
System Configuration Module
E-Commerce Big Data Logistics Supply Chain Control System
Based on Artificial Intelligence and Blockchain Using CNN
Reference: Hao Zhu (Procedia Computer Science 259 (2025) 923-930)
"""

import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
INVENTORY_DIR = PROJECT_ROOT / "inventory"
ANALYTICS_DIR = PROJECT_ROOT / "analytics"
BLOCKCHAIN_DIR = PROJECT_ROOT / "blockchain"
DECISION_DIR = PROJECT_ROOT / "decision_support"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
DATABASE_DIR = PROJECT_ROOT / "database"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
TESTS_DIR = PROJECT_ROOT / "tests"

# Ensure runtime directories exist
for directory in [DATA_DIR, DATABASE_DIR, OUTPUTS_DIR, GRAPHS_DIR, REPORTS_DIR, PREDICTIONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset File Paths
PRODUCTS_FILE = DATA_DIR / "products.csv"
INVENTORY_FILE = DATA_DIR / "inventory.csv"
EVENTS_FILE = DATA_DIR / "events.csv"

# Alternative dataset search paths (e.g. Desktop if copied or referenced)
DESKTOP_DATASET_DIR = Path(r"C:\Users\Sruthie\OneDrive\Desktop\Project\E-Commerce Big Data Logistics Dataset")

# Database Path
DATABASE_PATH = DATABASE_DIR / "supply_chain.db"

# Model Artifact Paths
CNN_MODEL_PATH = OUTPUTS_DIR / "models" / "cnn_demand_model.keras"
CNN_WEIGHTS_PATH = OUTPUTS_DIR / "models" / "cnn_weights.npz"
SCALER_PATH = OUTPUTS_DIR / "models" / "scaler.pkl"
ENCODERS_PATH = OUTPUTS_DIR / "models" / "encoders.pkl"
(OUTPUTS_DIR / "models").mkdir(parents=True, exist_ok=True)

# CNN Time-Series Sequence Hyperparameters
SEQUENCE_LENGTH = int(os.environ.get("SCM_SEQUENCE_LENGTH", 7))  # 7-day or 14-day history window
FORECAST_HORIZON = int(os.environ.get("SCM_FORECAST_HORIZON", 1))  # 1-day ahead demand prediction
TRAIN_SPLIT_RATIO = 0.70
VAL_SPLIT_RATIO = 0.15
TEST_SPLIT_RATIO = 0.15

# CNN Architecture Parameters
CNN_FILTERS_1 = 32
CNN_FILTERS_2 = 64
CNN_KERNEL_SIZE = 2
CNN_POOL_SIZE = 2
CNN_DENSE_UNITS = 64
CNN_DROPOUT = 0.20
LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 25
PATIENCE = 5

# Inventory Optimization Parameters (Eq 2 in Paper)
# C(Q) = K * (D/Q) + h * (Q/2) + p * D
DEFAULT_LEAD_TIME_DAYS = 3       # Supplier delivery lead time
DEFAULT_SERVICE_LEVEL_Z = 1.65   # 95% service level factor
DEFAULT_ORDER_COST_K = 50.0      # Fixed cost per order ($)
DEFAULT_HOLDING_RATE_H = 0.15    # Annual holding cost as % of unit price (15%)
DEFAULT_MIN_SAFETY_STOCK = 5     # Minimum safety stock buffer

# Blockchain Parameters (Eq 3 in Paper: H(m) = digest(m))
BLOCKCHAIN_DIFFICULTY = 2        # Proof-of-work difficulty (leading zeros)
BLOCK_TX_CAPACITY = 50           # Maximum transactions per block
GENESIS_PREV_HASH = "0" * 64

# Logging Configuration
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_LEVEL = os.environ.get("SCM_LOG_LEVEL", "INFO")
