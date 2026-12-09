"""
Dashboard Page 5: Logistics & Geographic Distribution Analytics
Maps regional demand density and warehouse stock distribution using geographical coordinates.
Accurately clarifies that physical transportation route network optimization is excluded
due to the absence of street-level delivery time-stamps.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any


def render_logistics_page(data_context: Dict[str, Any]):
    st.title("🚚 Logistics & Geographic Demand Analytics")
    st.caption("Spatial visualization of logistics centers, regional demand intensity, and stock distribution.")

    st.warning("⚠️ **Logistics Scope Disclaimer:** Street-level vehicle route optimization (TSP/VRP) is not claimed as the dataset lacks physical road network graphs and transit time data. This section provides macro geographic demand density and hub stock balance.")

    city_summary = data_context.get("city_summary")
    inventory_df = data_context.get("inventory_df")

    # City Coordinates Mapping
    # Events dataset contains latitude and longitude for each city
    if city_summary is not None and not city_summary.empty:
        # Aggregate stock per city
        stock_by_city = inventory_df.groupby("city")["available_stock"].sum().to_dict() if inventory_df is not None else {}
        city_map_df = city_summary.copy()
        city_map_df["available_stock"] = city_map_df["city"].map(stock_by_city).fillna(0).astype(int)
        city_map_df["demand_to_stock_ratio"] = (city_map_df["total_quantity"] / city_map_df["available_stock"].clip(lower=1)).round(2)

        # Geographic Scatter Map
        st.subheader("🗺️ Geographic Demand Hotspots & Warehouse Hubs")
        
        # Support Plotly 6+ (scatter_map) and legacy Plotly (scatter_mapbox)
        if hasattr(px, "scatter_map"):
            fig_map = px.scatter_map(
                city_map_df,
                lat="latitude",
                lon="longitude",
                hover_name="city",
                hover_data={
                    "total_quantity": True,
                    "available_stock": True,
                    "total_revenue": True,
                    "latitude": False,
                    "longitude": False
                },
                size="total_quantity",
                color="demand_to_stock_ratio",
                color_continuous_scale="Reds",
                size_max=35,
                zoom=4.2,
                center={"lat": 19.5, "lon": 77.5},
                map_style="carto-positron",
                title="Logistics Distribution Centers: Demand Volume (Size) vs Demand-to-Stock Ratio (Color)"
            )
        else:
            fig_map = px.scatter_mapbox(
                city_map_df,
                lat="latitude",
                lon="longitude",
                hover_name="city",
                hover_data={
                    "total_quantity": True,
                    "available_stock": True,
                    "total_revenue": True,
                    "latitude": False,
                    "longitude": False
                },
                size="total_quantity",
                color="demand_to_stock_ratio",
                color_continuous_scale="Reds",
                size_max=35,
                zoom=4.2,
                center={"lat": 19.5, "lon": 77.5},
                mapbox_style="carto-positron",
                title="Logistics Distribution Centers: Demand Volume (Size) vs Demand-to-Stock Ratio (Color)"
            )
        fig_map.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_map, use_container_width=True)

        st.markdown("---")

        # Regional Comparison
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Demand by Logistics Hub")
            fig_bar_demand = px.bar(
                city_map_df,
                x="city",
                y="total_quantity",
                color="total_quantity",
                color_continuous_scale="Blues",
                labels={"total_quantity": "Units Demanded", "city": "City Hub"}
            )
            fig_bar_demand.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_bar_demand, use_container_width=True)

        with col2:
            st.subheader("🏢 Stock Distribution by Hub")
            fig_bar_stock = px.bar(
                city_map_df,
                x="city",
                y="available_stock",
                color="available_stock",
                color_continuous_scale="Greens",
                labels={"available_stock": "Available Stock Units", "city": "City Hub"}
            )
            fig_bar_stock.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_bar_stock, use_container_width=True)

        # Hub Metric Data Table
        st.markdown("---")
        st.subheader("📋 Regional Logistics Metrics Summary")
        table_cols = ["city", "total_purchases", "total_quantity", "total_revenue", "available_stock", "demand_to_stock_ratio"]
        st.dataframe(city_map_df[table_cols], use_container_width=True, hide_index=True)
