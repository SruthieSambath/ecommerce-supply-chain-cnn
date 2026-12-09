"""
Dashboard Page 1: System Overview
Presents top-level operational KPIs, dataset summaries, system architecture,
and research project foundations based on Hao Zhu (2025).
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any


def render_overview_page(data_context: Dict[str, Any]):
    st.title("📦 E-Commerce Big Data Logistics Supply Chain Control System")
    st.caption("AI-Powered Demand Forecasting (1D CNN LOYO26) & Blockchain Transaction Integrity Verification")
    
    st.markdown("""
    > **Reference Paper:** *E-Commerce Big Data Logistics Supply Chain Control System Based on Artificial Intelligence and Blockchain*  
    > **Author:** Hao Zhu (2025) · *Procedia Computer Science 259 (2025) 923–930*  
    > **Algorithmic Enhancement:** Support Vector Machine (SVM) has been replaced with a deep **1D Convolutional Neural Network (CNN)** for non-linear time-series demand forecasting.
    """)

    kpis = data_context.get("kpis", {})

    # Top Metric Cards Row 1
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="Total Products",
            value=f"{kpis.get('total_products', 0):,}",
            help="Catalog items loaded from products.csv"
        )
    with col2:
        st.metric(
            label="Inventory Records",
            value=f"{kpis.get('total_inventory_units', 0):,} units",
            delta=f"{kpis.get('zero_stock_records', 0)} out of stock",
            delta_color="inverse",
            help="Snapshot records across 8 major logistics hubs"
        )
    with col3:
        st.metric(
            label="E-Commerce Events",
            value=f"{kpis.get('total_events', 0):,}",
            delta=f"{kpis.get('total_purchases', 0):,} purchases",
            help="Interactions: searches, views, cart additions, purchases"
        )
    with col4:
        st.metric(
            label="Total Units Sold",
            value=f"{kpis.get('total_units_sold', 0):,}",
            delta=f"${kpis.get('total_revenue', 0):,.2f} GMV",
            help="Total fulfilled order volume and gross merchandise value"
        )

    st.markdown("---")

    # Layout: System Architecture & Data Breakdown
    col_left, col_right = st.columns([1.1, 0.9])

    with col_left:
        st.subheader("🏛️ End-to-End System Architecture")
        st.markdown("""
        The system implements the 10-stage processing workflow defined in the research methodology:
        
        1. **Data Collection & Ingestion**: Ingests multi-modal transactional logs, product catalogs, and warehouse snapshots.
        2. **Cleaning & Temporal Feature Decomposition**: Normalizes timestamps, extracts cyclic calendar indicators, imputes zeros.
        3. **Continuous Calendar Grid Construction**: Fills zero-demand days per (product, city) to guarantee continuous time steps.
        4. **Deep 1D CNN Demand Forecasting**: Sequence-to-point Conv1D model predicting upcoming purchase quantities without SVM.
        5. **Inventory Optimization Engine**: Determines safety stock ($SS$), reorder points ($ROP$), and Economic Order Quantity ($EOQ$).
        6. **Blockchain Ledger Verification**: Local SHA-256 cryptographic chaining $H(m) = \\text{digest}(m)$ for immutable event tracking.
        7. **Decision Support System (DSS)**: Automatically synthesizes forecasts into urgent replenishment orders and transfers.
        8. **Interactive Visual Dashboard**: Real-time business intelligence for supply chain directors and dispatchers.
        """)

    with col_right:
        st.subheader("📊 Dataset Proportions & Event Flow")
        event_counts = data_context.get("event_counts_df")
        if event_counts is None:
            events_df = data_context.get("events_df")
            if events_df is not None:
                event_counts = events_df["event_type"].value_counts().reset_index()
                event_counts.columns = ["Event Type", "Count"]
        if event_counts is not None and not event_counts.empty:
            fig = px.pie(
                event_counts,
                names="Event Type",
                values="Count",
                hole=0.45,
                color="Event Type",
                color_discrete_map={
                    "search": "#636EFA",
                    "view": "#00CC96",
                    "cart": "#FFA15A",
                    "purchase": "#EF553B"
                }
            )
            fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=320)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # City Activity Matrix
    st.subheader("🏙️ City Logistics Activity Summary")
    city_summary = data_context.get("city_summary")
    if city_summary is not None and not city_summary.empty:
        fig_bar = px.bar(
            city_summary,
            x="city",
            y="total_revenue",
            color="total_purchases",
            labels={"total_revenue": "Total Revenue ($)", "city": "City Hub", "total_purchases": "Order Count"},
            title="Fulfilled Order Revenue by City Distribution Center",
            color_continuous_scale="Viridis"
        )
        fig_bar.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)
