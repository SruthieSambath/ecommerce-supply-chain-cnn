"""
Customer and E-Commerce Analytics Engine
Computes business performance metrics, engagement funnels, product rankings,
pricing analysis, and city-wise sales distribution.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def compute_overview_kpis(
    events_df: pd.DataFrame,
    products_df: pd.DataFrame,
    inventory_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Computes top-level executive KPIs across all datasets.
    """
    total_events = len(events_df)
    purchases_df = events_df[events_df["event_type"] == "purchase"]
    total_purchases = len(purchases_df)
    total_units_sold = int(purchases_df["quantity"].sum())
    total_revenue = float((purchases_df["price"] * purchases_df["quantity"]).sum())
    
    unique_users = events_df["user_id"].nunique()
    unique_products = products_df["product_id"].nunique()
    total_inventory = int(inventory_df["available_stock"].sum())
    low_stock_count = int((inventory_df["available_stock"] < 50).sum())
    zero_stock_count = int((inventory_df["available_stock"] == 0).sum())

    conversion_rate = (total_purchases / total_events * 100.0) if total_events > 0 else 0.0

    return {
        "total_events": total_events,
        "total_purchases": total_purchases,
        "total_units_sold": total_units_sold,
        "total_revenue": round(total_revenue, 2),
        "unique_users": unique_users,
        "total_products": unique_products,
        "total_inventory_units": total_inventory,
        "low_stock_records": low_stock_count,
        "zero_stock_records": zero_stock_count,
        "conversion_rate_pct": round(conversion_rate, 2),
        "avg_order_value": round(total_revenue / total_purchases, 2) if total_purchases > 0 else 0.0
    }


def compute_conversion_funnel(events_df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs the e-commerce engagement funnel:
    Views -> Searches -> Cart Additions -> Purchases
    """
    counts = events_df["event_type"].value_counts()
    views = counts.get("view", 0)
    searches = counts.get("search", 0)
    carts = counts.get("cart", 0)
    purchases = counts.get("purchase", 0)

    funnel_data = [
        {"Stage": "1. Product Views", "Count": int(views), "Stage_Conversion_Pct": 100.0},
        {"Stage": "2. Product Searches", "Count": int(searches), "Stage_Conversion_Pct": round((searches / views * 100), 2) if views > 0 else 0.0},
        {"Stage": "3. Add to Cart", "Count": int(carts), "Stage_Conversion_Pct": round((carts / searches * 100), 2) if searches > 0 else 0.0},
        {"Stage": "4. Purchases", "Count": int(purchases), "Stage_Conversion_Pct": round((purchases / carts * 100), 2) if carts > 0 else 0.0}
    ]
    return pd.DataFrame(funnel_data)


def compute_product_rankings(
    events_df: pd.DataFrame,
    products_df: Optional[pd.DataFrame] = None,
    top_n: int = 10
) -> Dict[str, pd.DataFrame]:
    """
    Ranks products across interaction categories:
    - Most Searched
    - Most Viewed
    - Most Added to Cart
    - Best-Selling (by Quantity and by Revenue)
    """
    name_map = products_df.set_index("product_id")["product_name"].to_dict() if products_df is not None else {}
    cat_map = products_df.set_index("product_id")["category"].to_dict() if products_df is not None else {}

    def format_ranking(series, col_name):
        df_rank = series.head(top_n).reset_index()
        df_rank.columns = ["product_id", col_name]
        df_rank["product_name"] = df_rank["product_id"].map(name_map).fillna(df_rank["product_id"])
        df_rank["category"] = df_rank["product_id"].map(cat_map).fillna("Unknown")
        return df_rank[["product_id", "product_name", "category", col_name]]

    # 1. Most Searched
    searches = events_df[events_df["event_type"] == "search"]["product_id"].value_counts()
    top_searched = format_ranking(searches, "search_count")

    # 2. Most Viewed
    views = events_df[events_df["event_type"] == "view"]["product_id"].value_counts()
    top_viewed = format_ranking(views, "view_count")

    # 3. Most Added to Cart
    carts = events_df[events_df["event_type"] == "cart"]["product_id"].value_counts()
    top_carted = format_ranking(carts, "cart_count")

    # 4. Best Selling by Quantity
    purchases = events_df[events_df["event_type"] == "purchase"]
    sales_qty = purchases.groupby("product_id")["quantity"].sum().sort_values(ascending=False)
    top_selling_qty = format_ranking(sales_qty, "total_quantity_sold")

    # 5. Best Selling by Revenue
    purchases_with_rev = purchases.copy()
    purchases_with_rev["revenue"] = purchases_with_rev["price"] * purchases_with_rev["quantity"]
    sales_rev = purchases_with_rev.groupby("product_id")["revenue"].sum().sort_values(ascending=False)
    top_selling_rev = format_ranking(sales_rev, "total_revenue")
    top_selling_rev["total_revenue"] = top_selling_rev["total_revenue"].round(2)

    return {
        "top_searched": top_searched,
        "top_viewed": top_viewed,
        "top_carted": top_carted,
        "top_selling_qty": top_selling_qty,
        "top_selling_rev": top_selling_rev
    }


def compute_category_and_city_breakdown(
    events_df: pd.DataFrame,
    products_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes revenue and transaction volume breakdowns by category and by city.
    """
    purchases = events_df[events_df["event_type"] == "purchase"].copy()
    purchases["revenue"] = purchases["price"] * purchases["quantity"]
    
    # Merge category
    cat_map = products_df.set_index("product_id")["category"].to_dict()
    purchases["category"] = purchases["product_id"].map(cat_map).fillna("Unknown")

    # Category breakdown
    category_summary = purchases.groupby("category").agg(
        total_purchases=("event_id", "count"),
        total_quantity=("quantity", "sum"),
        total_revenue=("revenue", "sum"),
        avg_unit_price=("price", "mean"),
        avg_discount=("discount_percent", "mean")
    ).reset_index()
    category_summary["total_revenue"] = category_summary["total_revenue"].round(2)
    category_summary["avg_unit_price"] = category_summary["avg_unit_price"].round(2)
    category_summary["avg_discount"] = category_summary["avg_discount"].round(2)
    category_summary = category_summary.sort_values(by="total_revenue", ascending=False)

    # City breakdown
    city_summary = purchases.groupby("city").agg(
        total_purchases=("event_id", "count"),
        total_quantity=("quantity", "sum"),
        total_revenue=("revenue", "sum"),
        latitude=("latitude", "first"),
        longitude=("longitude", "first")
    ).reset_index()
    city_summary["total_revenue"] = city_summary["total_revenue"].round(2)
    city_summary = city_summary.sort_values(by="total_revenue", ascending=False)

    return category_summary, city_summary
