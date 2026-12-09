"""
Data Cleaning and Validation Pipeline
Performs sanitization, timestamp conversion, temporal feature decomposition,
and anomaly removal across products, inventory, and events data.
"""

import logging
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def clean_products_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sanitize product records: enforce valid pricing, standard strings, and uniqueness.
    """
    cleaned = df.copy()
    cleaned["product_id"] = cleaned["product_id"].astype(str).str.strip()
    cleaned["product_name"] = cleaned["product_name"].astype(str).str.strip()
    cleaned["category"] = cleaned["category"].astype(str).str.strip().str.title()
    
    # Base price validation
    cleaned["base_price"] = pd.to_numeric(cleaned["base_price"], errors="coerce")
    median_price = cleaned["base_price"].median()
    cleaned["base_price"] = cleaned["base_price"].fillna(median_price)
    cleaned["base_price"] = cleaned["base_price"].clip(lower=1.0)

    # Drop duplicates
    initial_len = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["product_id"])
    if len(cleaned) < initial_len:
        logger.info("Removed %d duplicate products.", initial_len - len(cleaned))

    return cleaned


def clean_inventory_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sanitize inventory snapshot: enforce non-negative stock and canonical dates.
    """
    cleaned = df.copy()
    cleaned["product_id"] = cleaned["product_id"].astype(str).str.strip()
    cleaned["city"] = cleaned["city"].astype(str).str.strip().str.title()

    # Stock validation
    cleaned["available_stock"] = pd.to_numeric(cleaned["available_stock"], errors="coerce").fillna(0)
    cleaned["available_stock"] = cleaned["available_stock"].clip(lower=0).astype(int)

    # Date normalization
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    
    cleaned = cleaned.drop_duplicates(subset=["product_id", "city"])
    return cleaned


def clean_events_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and enrich raw events stream:
    - Parses timestamp to datetime
    - Extracts day, week, month, weekday, is_weekend
    - Validates price, discount, and purchase quantities
    - Filters invalid event types
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Strip and format string columns
    cleaned["event_id"] = cleaned["event_id"].astype(str).str.strip()
    cleaned["user_id"] = cleaned["user_id"].astype(str).str.strip()
    cleaned["product_id"] = cleaned["product_id"].astype(str).str.strip()
    cleaned["event_type"] = cleaned["event_type"].astype(str).str.strip().str.lower()
    cleaned["city"] = cleaned["city"].astype(str).str.strip().str.title()
    cleaned["state"] = cleaned["state"].astype(str).str.strip().str.title()

    # Filter to recognized event types
    valid_events = {"search", "view", "cart", "purchase"}
    cleaned = cleaned[cleaned["event_type"].isin(valid_events)]

    # Parse timestamps
    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce")
    cleaned = cleaned.dropna(subset=["timestamp"])

    # Temporal feature extraction
    cleaned["date"] = cleaned["timestamp"].dt.strftime("%Y-%m-%d")
    cleaned["year"] = cleaned["timestamp"].dt.year
    cleaned["month"] = cleaned["timestamp"].dt.month
    cleaned["day"] = cleaned["timestamp"].dt.day
    cleaned["day_of_week"] = cleaned["timestamp"].dt.dayofweek  # Monday=0, Sunday=6
    cleaned["day_name"] = cleaned["timestamp"].dt.day_name()
    cleaned["week"] = cleaned["timestamp"].dt.isocalendar().week.astype(int)
    cleaned["is_weekend"] = cleaned["day_of_week"].isin([5, 6]).astype(int)

    # Numerical sanitization
    cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce").fillna(0.0).clip(lower=0.0)
    cleaned["discount_percent"] = pd.to_numeric(cleaned["discount_percent"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=100.0)
    cleaned["quantity"] = pd.to_numeric(cleaned["quantity"], errors="coerce").fillna(1).astype(int)
    
    # Quantity rule: searches/views/cart interactions inherently count as 1 event; purchases carry purchase quantity
    cleaned.loc[cleaned["event_type"] != "purchase", "quantity"] = 1
    cleaned["quantity"] = cleaned["quantity"].clip(lower=1)

    logger.info("Events cleaned: retained %d of %d rows (%.2f%%).", len(cleaned), initial_rows, (len(cleaned) / initial_rows) * 100)
    return cleaned
