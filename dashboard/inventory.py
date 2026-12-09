"""
Dashboard Page 3: Inventory Management & Optimization
Monitors city-wise stock availability, highlights low/zero-stock alerts,
and generates operational reorder recommendations based on EOQ and ROP formulas.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from typing import Dict, Any

from inventory.inventory_optimizer import (
    generate_inventory_recommendations, identify_intercity_transfers
)


def render_inventory_page(data_context: Dict[str, Any]):
    st.title("📦 Multi-City Inventory Management & Optimization")
    st.caption("Inventory coverage tracking and automated replenishment recommendations based on Hao Zhu (2025) Eq (2).")

    inventory_df = data_context.get("inventory_df")
    products_df = data_context.get("products_df")
    predictions_df = data_context.get("predictions_df")

    # Sidebar / Expander for Inventory Parameters
    with st.expander("⚙️ Configure Replenishment Parameters", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            lead_time = st.number_input("Supplier Lead Time (Days)", min_value=1, max_value=30, value=3)
        with c2:
            service_level_z = st.selectbox(
                "Service Level Factor (Z)",
                options=[1.28, 1.65, 1.96, 2.33],
                index=1,
                format_func=lambda z: {1.28: "90% (Z=1.28)", 1.65: "95% (Z=1.65)", 1.96: "97.5% (Z=1.96)", 2.33: "99% (Z=2.33)"}[z]
            )
        with c3:
            order_cost_k = st.number_input("Fixed Order Cost K ($)", min_value=5.0, max_value=500.0, value=50.0, step=5.0)
        with c4:
            holding_rate_h = st.slider("Annual Holding Rate (% of Price)", min_value=5, max_value=40, value=15, step=1) / 100.0

    # Compute recommendations using selected parameters
    recs_df = generate_inventory_recommendations(
        inventory_df=inventory_df,
        predictions_df=predictions_df,
        products_df=products_df,
        lead_time_days=lead_time,
        service_level_z=service_level_z,
        order_cost_k=order_cost_k,
        holding_rate_h=holding_rate_h
    )

    # Status summary metric cards
    out_of_stock = (recs_df["status"] == "OUT_OF_STOCK").sum()
    critical = (recs_df["status"] == "CRITICAL").sum()
    low_stock = (recs_df["status"] == "LOW_STOCK").sum()
    adequate = (recs_df["status"] == "ADEQUATE").sum()
    excess = (recs_df["status"] == "EXCESS").sum()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Out of Stock (Zero)", f"{out_of_stock:,}", delta="Urgent action", delta_color="inverse")
    m2.metric("Critical (< Safety Stock)", f"{critical:,}", delta="High Risk", delta_color="inverse")
    m3.metric("Low Stock (< ROP)", f"{low_stock:,}", delta="Replenish")
    m4.metric("Adequate Stock", f"{adequate:,}", delta="Healthy", delta_color="normal")
    m5.metric("Excess Stock", f"{excess:,}", delta="Surplus Capital", delta_color="off")

    st.markdown("---")

    # City Stock Distribution Chart
    st.subheader("🏙️ City Stock Availability vs Predicted Demand")
    city_group = recs_df.groupby("city").agg(
        total_stock=("available_stock", "sum"),
        total_demand=("predicted_daily_demand", "sum")
    ).reset_index()

    fig_city = px.bar(
        city_group,
        x="city",
        y=["total_stock", "total_demand"],
        barmode="group",
        labels={"value": "Total Units", "city": "City Hub", "variable": "Metric"},
        color_discrete_map={"total_stock": "#2CA02C", "total_demand": "#1F77B4"}
    )
    fig_city.update_layout(height=340, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_city, use_container_width=True)

    st.markdown("---")

    # Filters and Detailed Table
    st.subheader("📋 Replenishment Order Recommendations Table")
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        city_filter = st.multiselect("Filter by City", options=sorted(recs_df["city"].unique().tolist()), default=[])
    with f_col2:
        status_filter = st.multiselect(
            "Filter by Stock Status",
            options=["OUT_OF_STOCK", "CRITICAL", "LOW_STOCK", "ADEQUATE", "EXCESS"],
            default=["OUT_OF_STOCK", "CRITICAL", "LOW_STOCK"]
        )
    with f_col3:
        search_kw = st.text_input("Search Product ID or Name", "")

    filtered_df = recs_df.copy()
    if city_filter:
        filtered_df = filtered_df[filtered_df["city"].isin(city_filter)]
    if status_filter:
        filtered_df = filtered_df[filtered_df["status"].isin(status_filter)]
    if search_kw:
        filtered_df = filtered_df[
            filtered_df["product_id"].str.contains(search_kw, case=False) |
            filtered_df["product_name"].str.contains(search_kw, case=False)
        ]

    st.write(f"Showing **{len(filtered_df):,}** records matching filters:")
    cols_to_show = [
        "product_id", "product_name", "category", "city", "available_stock",
        "predicted_daily_demand", "stock_coverage_days", "reorder_point",
        "safety_stock", "eoq", "status", "recommended_order_quantity", "estimated_order_cost"
    ]
    st.dataframe(filtered_df[cols_to_show], use_container_width=True, hide_index=True)

    # Inter-city stock transfers
    st.markdown("---")
    st.subheader("🔄 Inter-City Stock Balancing (Surplus to Deficit Transfers)")
    transfers_df = identify_intercity_transfers(recs_df)
    if not transfers_df.empty:
        st.info(f"Identified **{len(transfers_df)}** optimal internal transfers to balance inventory across regions without new external supplier purchases.")
        st.dataframe(transfers_df.head(20), use_container_width=True, hide_index=True)
    else:
        st.success("All cities have balanced stock profiles relative to local demand.")
