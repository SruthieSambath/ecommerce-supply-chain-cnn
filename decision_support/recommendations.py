"""
Decision Support System (DSS) Recommendations Engine
Combines 1D CNN demand forecasts, inventory coverage, and logistics constraints
to generate strategic supply chain decisions and operational reorder priorities.
"""

import logging
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def generate_dss_insights(
    recs_df: pd.DataFrame,
    events_df: pd.DataFrame,
    products_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Produces executive business decisions answering core strategic questions:
    1. Products requiring urgent replenishment
    2. High-demand geographic cities
    3. Category revenue drivers and stockout risk
    4. Capital allocation priorities
    """
    logger.info("Computing Decision Support System synthesis...")

    # 1. Urgent Replenishments (OUT_OF_STOCK and CRITICAL)
    critical_recs = recs_df[recs_df["status"].isin(["OUT_OF_STOCK", "CRITICAL"])].copy()
    critical_recs["urgency_score"] = (
        critical_recs["predicted_daily_demand"] * 2.0 +
        (critical_recs["reorder_point"] - critical_recs["available_stock"]).clip(lower=0)
    ).round(2)
    top_priority_products = critical_recs.sort_values(by="urgency_score", ascending=False).head(15)

    # 2. City-wise Demand & Stock Balance
    city_balance = recs_df.groupby("city").agg(
        total_available_stock=("available_stock", "sum"),
        total_predicted_demand=("predicted_daily_demand", "sum"),
        low_stock_items=("status", lambda s: (s.isin(["OUT_OF_STOCK", "CRITICAL", "LOW_STOCK"])).sum()),
        excess_items=("status", lambda s: (s == "EXCESS").sum())
    ).reset_index()
    city_balance["stock_to_demand_ratio"] = (city_balance["total_available_stock"] / city_balance["total_predicted_demand"].clip(lower=0.1)).round(2)
    city_balance = city_balance.sort_values(by="total_predicted_demand", ascending=False)

    # 3. Category Priority Assessment
    cat_balance = recs_df.groupby("category").agg(
        total_skus=("product_id", "nunique"),
        total_demand=("predicted_daily_demand", "sum"),
        reorder_skus=("recommended_order_quantity", lambda q: (q > 0).sum()),
        capital_required=("estimated_order_cost", "sum")
    ).reset_index().sort_values(by="capital_required", ascending=False)

    # 4. Total Budget Estimation for Recommended Reorders
    total_reorder_units = int(recs_df["recommended_order_quantity"].sum())
    total_capital_required = float(recs_df["estimated_order_cost"].sum())

    # 5. Strategic Recommendations List
    strategic_bulletins = []
    if not critical_recs.empty:
        strategic_bulletins.append({
            "level": "CRITICAL",
            "title": f"{len(critical_recs)} Products in Immediate Stockout Risk",
            "action": f"Initiate expedited procurement for {int(critical_recs['recommended_order_quantity'].sum())} units across critical SKUs."
        })

    highest_demand_city = city_balance.iloc[0]["city"] if not city_balance.empty else "N/A"
    strategic_bulletins.append({
        "level": "INFO",
        "title": f"Primary Logistics Hub: {highest_demand_city}",
        "action": f"Allocate highest fulfillment warehouse throughput and priority delivery corridors to {highest_demand_city}."
    })

    excess_count = (recs_df["status"] == "EXCESS").sum()
    if excess_count > 0:
        strategic_bulletins.append({
            "level": "WARNING",
            "title": f"{excess_count} SKUs with Surplus / Excess Inventory",
            "action": "Consider promotional discounting or inter-city transfer to prevent excessive carrying holding costs (paper Eq 2)."
        })

    return {
        "top_priority_products": top_priority_products,
        "city_balance": city_balance,
        "category_balance": cat_balance,
        "total_reorder_units": total_reorder_units,
        "total_capital_required": round(total_capital_required, 2),
        "strategic_bulletins": strategic_bulletins
    }


def dataframe_to_markdown_simple(df: pd.DataFrame) -> str:
    """Format DataFrame as markdown table without requiring external tabulate dependency."""
    headers = [str(c) for c in df.columns]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    data_lines = []
    for _, row in df.iterrows():
        row_str = "| " + " | ".join(str(val) for val in row) + " |"
        data_lines.append(row_str)
    return "\n".join([header_line, sep_line] + data_lines)


def format_dss_markdown_report(dss_summary: Dict[str, Any]) -> str:
    """Formats executive DSS insights into a publication-grade markdown document."""
    report = []
    report.append("# E-Commerce Logistics Decision Support System (DSS) Report")
    report.append(f"**Generated Total Capital Requirement:** ${dss_summary['total_capital_required']:,.2f}")
    report.append(f"**Total Recommended Replenishment Units:** {dss_summary['total_reorder_units']:,} units\n")

    report.append("## 1. Strategic Bulletins & Operational Directives")
    for b in dss_summary["strategic_bulletins"]:
        report.append(f"- **[{b['level']}] {b['title']}**: {b['action']}")

    report.append("\n## 2. City Logistics and Stock Balance")
    city_df = dss_summary["city_balance"]
    report.append(dataframe_to_markdown_simple(city_df))

    report.append("\n## 3. High-Priority Replenishment SKUs (Top 10)")
    top_p = dss_summary["top_priority_products"][
        ["product_id", "product_name", "city", "available_stock", "predicted_daily_demand", "recommended_order_quantity", "estimated_order_cost"]
    ].head(10)
    report.append(dataframe_to_markdown_simple(top_p))

    return "\n".join(report)
