"""
Inventory Optimization and Stock Replenishment Module
Implements inventory analytics based on 1D CNN demand forecasts and operational supply chain formulas.
Formulas from Hao Zhu (2025):
Eq 2: C(Q) = K * (D / Q) + h * (Q / 2) + p * D
EOQ: sqrt((2 * D * K) / h)
Reorder Point (ROP): (Expected Daily Demand * Lead Time) + Safety Stock
Safety Stock (SS): Z * std_dev * sqrt(Lead Time)
Stock Coverage: Current Stock / Expected Daily Demand
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from config.config import (
    DEFAULT_LEAD_TIME_DAYS, DEFAULT_SERVICE_LEVEL_Z,
    DEFAULT_ORDER_COST_K, DEFAULT_HOLDING_RATE_H, DEFAULT_MIN_SAFETY_STOCK
)

logger = logging.getLogger(__name__)


def calculate_safety_stock(
    demand_std: float,
    lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
    service_level_z: float = DEFAULT_SERVICE_LEVEL_Z,
    min_safety_stock: int = DEFAULT_MIN_SAFETY_STOCK
) -> float:
    """
    Computes statistical safety stock:
    SS = Z * sigma_d * sqrt(L)
    """
    std = max(0.1, float(demand_std))
    ss = service_level_z * std * np.sqrt(max(1, lead_time_days))
    return float(max(min_safety_stock, round(ss, 2)))


def calculate_reorder_point(
    predicted_daily_demand: float,
    safety_stock: float,
    lead_time_days: int = DEFAULT_LEAD_TIME_DAYS
) -> float:
    """
    Computes Reorder Point (ROP):
    ROP = (d * L) + SS
    """
    expected_lead_demand = max(0.0, predicted_daily_demand) * max(1, lead_time_days)
    rop = expected_lead_demand + safety_stock
    return float(round(rop, 2))


def calculate_eoq(
    predicted_daily_demand: float,
    unit_price: float,
    order_cost_k: float = DEFAULT_ORDER_COST_K,
    holding_rate_h: float = DEFAULT_HOLDING_RATE_H
) -> float:
    """
    Computes Economic Order Quantity (EOQ):
    EOQ = sqrt((2 * D * K) / h_unit)
    where D = Annual Demand (365 * daily demand), h_unit = holding_rate * unit_price
    Eq (2) in paper: C(Q) = K*(D/Q) + h*(Q/2) + p*D
    """
    daily_d = max(0.01, predicted_daily_demand)
    annual_demand = daily_d * 365.0
    h_unit = max(0.5, unit_price * holding_rate_h)
    
    eoq = np.sqrt((2.0 * annual_demand * max(1.0, order_cost_k)) / h_unit)
    return float(max(1.0, round(eoq, 2)))


def calculate_inventory_cost(
    q: float,
    daily_demand: float,
    unit_price: float,
    order_cost_k: float = DEFAULT_ORDER_COST_K,
    holding_rate_h: float = DEFAULT_HOLDING_RATE_H
) -> float:
    """
    Calculates total inventory management cost according to paper Eq (2):
    C(Q) = K * (D / Q) + h * (Q / 2) + p * D
    """
    annual_demand = max(0.01, daily_demand) * 365.0
    h_unit = max(0.5, unit_price * holding_rate_h)
    q_safe = max(1.0, q)
    
    ordering_cost = order_cost_k * (annual_demand / q_safe)
    holding_cost = h_unit * (q_safe / 2.0)
    purchase_cost = unit_price * annual_demand
    
    return float(ordering_cost + holding_cost + purchase_cost)


def generate_inventory_recommendations(
    inventory_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    products_df: Optional[pd.DataFrame] = None,
    lead_time_days: int = DEFAULT_LEAD_TIME_DAYS,
    service_level_z: float = DEFAULT_SERVICE_LEVEL_Z,
    order_cost_k: float = DEFAULT_ORDER_COST_K,
    holding_rate_h: float = DEFAULT_HOLDING_RATE_H
) -> pd.DataFrame:
    """
    Combines inventory snapshot and CNN predicted demand to evaluate:
    - Current stock vs demand
    - Stock coverage (days of inventory)
    - Reorder point & Safety stock
    - Recommended order quantity
    - Stock status: OUT_OF_STOCK, CRITICAL, LOW_STOCK, ADEQUATE, EXCESS
    """
    logger.info("Generating replenishment recommendations for %d inventory records...", len(inventory_df))
    
    # Merge inventory with predictions on (product_id, city)
    merged = pd.merge(inventory_df, predictions_df, on=["product_id", "city"], how="left")
    merged["predicted_demand"] = merged["predicted_demand"].fillna(1.0).clip(lower=0.1)

    # Attach product pricing if available
    if products_df is not None:
        price_map = products_df.set_index("product_id")["base_price"].to_dict()
        cat_map = products_df.set_index("product_id")["category"].to_dict()
        name_map = products_df.set_index("product_id")["product_name"].to_dict()
        merged["base_price"] = merged["product_id"].map(price_map).fillna(100.0)
        merged["category"] = merged["product_id"].map(cat_map).fillna("General")
        merged["product_name"] = merged["product_id"].map(name_map).fillna(merged["product_id"])
    else:
        merged["base_price"] = 100.0
        merged["category"] = "General"
        merged["product_name"] = merged["product_id"]

    results = []
    for _, row in merged.iterrows():
        p_id = row["product_id"]
        city = row["city"]
        stock = int(row["available_stock"])
        pred_d = float(row["predicted_demand"])
        price = float(row["base_price"])

        # Demand std approximation based on Poisson/empirical coefficient of variation
        demand_std = max(0.5, pred_d * 0.4)
        ss = calculate_safety_stock(demand_std, lead_time_days, service_level_z)
        rop = calculate_reorder_point(pred_d, ss, lead_time_days)
        eoq = calculate_eoq(pred_d, price, order_cost_k, holding_rate_h)

        # Days of coverage
        coverage_days = float(stock / pred_d) if pred_d > 0 else 999.0

        # Status categorization
        if stock == 0:
            status = "OUT_OF_STOCK"
            recommended_order = int(np.ceil(max(rop, eoq)))
            priority = 1
        elif stock <= ss:
            status = "CRITICAL"
            recommended_order = int(np.ceil(max(rop - stock + ss, eoq)))
            priority = 2
        elif stock <= rop:
            status = "LOW_STOCK"
            recommended_order = int(np.ceil(max(rop - stock, eoq)))
            priority = 3
        elif coverage_days > 45.0 or stock > 3.0 * rop:
            status = "EXCESS"
            recommended_order = 0
            priority = 5
        else:
            status = "ADEQUATE"
            recommended_order = 0
            priority = 4

        results.append({
            "product_id": p_id,
            "product_name": row["product_name"],
            "category": row["category"],
            "city": city,
            "available_stock": stock,
            "predicted_daily_demand": round(pred_d, 2),
            "stock_coverage_days": round(coverage_days, 1),
            "safety_stock": round(ss, 1),
            "reorder_point": round(rop, 1),
            "eoq": round(eoq, 1),
            "status": status,
            "priority": priority,
            "recommended_order_quantity": recommended_order,
            "estimated_order_cost": round(recommended_order * price, 2)
        })

    recs_df = pd.DataFrame(results)
    recs_df = recs_df.sort_values(by=["priority", "available_stock"], ascending=[True, True]).reset_index(drop=True)
    logger.info("Replenishment recommendations generated: %d total, %d requiring reorders.",
                len(recs_df), (recs_df["recommended_order_quantity"] > 0).sum())
    return recs_df


def identify_intercity_transfers(recs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifies inventory balancing opportunities across cities:
    Transfers excess stock from one city to replenish critical shortages in another.
    """
    critical = recs_df[recs_df["status"].isin(["OUT_OF_STOCK", "CRITICAL"])].copy()
    excess = recs_df[recs_df["status"] == "EXCESS"].copy()

    transfers = []
    for _, crit_row in critical.iterrows():
        p_id = crit_row["product_id"]
        needed = int(crit_row["recommended_order_quantity"])
        matching_excess = excess[excess["product_id"] == p_id]
        
        for _, ex_row in matching_excess.iterrows():
            avail_surplus = int(ex_row["available_stock"] - ex_row["reorder_point"])
            if avail_surplus > 0 and needed > 0:
                transfer_qty = min(needed, avail_surplus)
                transfers.append({
                    "product_id": p_id,
                    "product_name": crit_row["product_name"],
                    "from_city": ex_row["city"],
                    "to_city": crit_row["city"],
                    "transfer_quantity": transfer_qty,
                    "reason": f"Relieve {crit_row['status']} in {crit_row['city']} from surplus in {ex_row['city']}"
                })
                needed -= transfer_qty

    return pd.DataFrame(transfers)
