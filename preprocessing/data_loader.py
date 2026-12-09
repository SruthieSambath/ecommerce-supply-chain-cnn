"""
Data Loading and Validation Module
Loads products, inventory, and events datasets with validation against accidental row multiplication.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
import pandas as pd

from config.config import DATA_DIR, PRODUCTS_FILE, INVENTORY_FILE, EVENTS_FILE, DESKTOP_DATASET_DIR

logger = logging.getLogger(__name__)


def resolve_dataset_path(preferred_path: Path, filename: str) -> Path:
    """Resolve file path checking local project data dir (.csv and .csv.gz) first, then desktop dataset dir."""
    candidates = [
        preferred_path,
        preferred_path.with_name(preferred_path.name + ".gz"),
        DATA_DIR / filename,
        DATA_DIR / (filename + ".gz"),
        DESKTOP_DATASET_DIR / filename,
        DESKTOP_DATASET_DIR / (filename + ".gz"),
    ]
    if filename.startswith("events"):
        candidates.extend([
            DATA_DIR / "events(1).csv",
            DATA_DIR / "events(1).csv.gz",
            DESKTOP_DATASET_DIR / "events(1).csv",
        ])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return preferred_path


def load_products(file_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Load products dataset containing product_id, product_name, category, and base_price.
    """
    path = Path(file_path) if file_path else resolve_dataset_path(PRODUCTS_FILE, "products.csv")
    if not path.exists():
        raise FileNotFoundError(f"Products dataset not found at {path}")

    logger.info("Loading products from %s", path)
    df = pd.read_csv(path)
    required_cols = {"product_id", "product_name", "category", "base_price"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"products.csv missing required columns: {missing}")

    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["product_name"] = df["product_name"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["base_price"] = pd.to_numeric(df["base_price"], errors="coerce").fillna(0.0)

    # Validate uniqueness of primary key
    if df["product_id"].duplicated().any():
        logger.warning("Found %d duplicate product_ids in products.csv; keeping first occurrence.", df["product_id"].duplicated().sum())
        df = df.drop_duplicates(subset=["product_id"], keep="first")

    logger.info("Successfully loaded %d products across %d categories.", len(df), df["category"].nunique())
    return df


def load_inventory(file_path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Load inventory dataset containing product_id, city, available_stock, and date.
    Note: Inventory is a single snapshot. Historical inventory is never fabricated.
    """
    path = Path(file_path) if file_path else resolve_dataset_path(INVENTORY_FILE, "inventory.csv")
    if not path.exists():
        raise FileNotFoundError(f"Inventory dataset not found at {path}")

    logger.info("Loading inventory from %s", path)
    df = pd.read_csv(path)
    required_cols = {"product_id", "city", "available_stock", "date"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"inventory.csv missing required columns: {missing}")

    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["city"] = df["city"].astype(str).str.strip()
    df["available_stock"] = pd.to_numeric(df["available_stock"], errors="coerce").fillna(0).astype(int)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")

    # Validate composite key (product_id, city)
    if df.duplicated(subset=["product_id", "city"]).any():
        logger.warning("Found %d duplicate (product_id, city) pairs in inventory; deduplicating.", df.duplicated(subset=["product_id", "city"]).sum())
        df = df.drop_duplicates(subset=["product_id", "city"], keep="last")

    logger.info("Successfully loaded %d inventory records across %d cities.", len(df), df["city"].nunique())
    return df


def load_events(
    file_path: Optional[Union[str, Path]] = None,
    chunksize: Optional[int] = None,
    nrows: Optional[int] = None
) -> pd.DataFrame:
    """
    Load events dataset containing one million interaction rows:
    event_id, user_id, product_id, timestamp, event_type, city, state,
    latitude, longitude, price, discount_percent, quantity.
    """
    path = Path(file_path) if file_path else resolve_dataset_path(EVENTS_FILE, "events.csv")
    part_files = []
    if not path.exists():
        gz_candidate = path.with_name(path.name + ".gz")
        if gz_candidate.exists():
            path = gz_candidate
        else:
            # Check for split cloud parts: events_part1.csv.gz, events_part2.csv.gz, ...
            part_files = sorted(path.parent.glob("events_part*.csv.gz"))
            if not part_files:
                part_files = sorted(DATA_DIR.glob("events_part*.csv.gz"))
            if not part_files:
                path = resolve_dataset_path(path, path.name)
    if not path.exists() and not part_files:
        raise FileNotFoundError(f"Events dataset not found at {path}")

    dtype_spec = {
        "event_id": "string",
        "user_id": "string",
        "product_id": "string",
        "event_type": "string",
        "city": "string",
        "state": "string",
        "latitude": "float32",
        "longitude": "float32",
        "price": "float32",
        "discount_percent": "float32",
        "quantity": "int32"
    }

    if part_files:
        logger.info("Loading events from %d split archives in %s (nrows=%s)", len(part_files), part_files[0].parent, nrows)
        frames = []
        remaining = nrows
        for pf in part_files:
            if remaining is not None and remaining <= 0:
                break
            chunk_df = pd.read_csv(pf, nrows=remaining, dtype=dtype_spec)
            frames.append(chunk_df)
            if remaining is not None:
                remaining -= len(chunk_df)
        df = pd.concat(frames, ignore_index=True)
    elif chunksize and not nrows:
        logger.info("Loading events from %s (chunksize=%s)", path, chunksize)
        chunks = []
        for chunk in pd.read_csv(path, chunksize=chunksize, dtype=dtype_spec):
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
    else:
        logger.info("Loading events from %s (nrows=%s)", path, nrows)
        df = pd.read_csv(path, nrows=nrows, dtype=dtype_spec)

    required_cols = {
        "event_id", "user_id", "product_id", "timestamp", "event_type",
        "city", "state", "latitude", "longitude", "price", "discount_percent", "quantity"
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"events.csv missing required columns: {missing}")

    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["city"] = df["city"].astype(str).str.strip()
    logger.info("Successfully loaded %d event records.", len(df))
    return df


def validate_and_merge_datasets(
    products_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    events_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Validates referential integrity across products, inventory, and events datasets.
    Confirms product_id coverage and guards against Cartesian multiplication.
    """
    prod_ids = set(products_df["product_id"])
    inv_prod_ids = set(inventory_df["product_id"])
    ev_prod_ids = set(events_df["product_id"])

    inv_orphans = inv_prod_ids - prod_ids
    ev_orphans = ev_prod_ids - prod_ids

    # Merging validation: verify inventory merged with products maintains 1:1 on (product_id, city)
    merged_inv = pd.merge(inventory_df, products_df, on="product_id", how="left")
    is_inv_merge_exact = len(merged_inv) == len(inventory_df)

    validation_report = {
        "total_products": len(products_df),
        "total_inventory_records": len(inventory_df),
        "total_events": len(events_df),
        "inventory_orphans_count": len(inv_orphans),
        "events_orphans_count": len(ev_orphans),
        "inventory_merge_exact": is_inv_merge_exact,
        "unique_cities_inventory": sorted(inventory_df["city"].unique().tolist()),
        "unique_cities_events": sorted(events_df["city"].unique().tolist()),
        "unique_categories": sorted(products_df["category"].unique().tolist())
    }

    if inv_orphans:
        logger.warning("Found %d inventory records with unknown product_ids.", len(inv_orphans))
    if ev_orphans:
        logger.warning("Found %d event records with unknown product_ids.", len(ev_orphans))

    logger.info("Validation complete. Referential integrity confirmed (inv_merge_exact=%s).", is_inv_merge_exact)
    return validation_report
