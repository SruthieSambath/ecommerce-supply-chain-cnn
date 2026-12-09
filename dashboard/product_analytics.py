"""
Dashboard Page 2: Product & Customer Analytics
Explores category distributions, pricing dynamics, customer conversion funnels,
and SKU performance rankings.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any


def render_product_analytics_page(data_context: Dict[str, Any]):
    st.title("🏷️ Product & Customer Engagement Analytics")
    st.caption("Deep behavioral analytics on customer interactions, product categories, and pricing patterns.")

    products_df = data_context.get("products_df")
    category_summary = data_context.get("category_summary")
    rankings = data_context.get("rankings", {})
    funnel_df = data_context.get("funnel_df")

    # Section 1: Conversion Funnel & Category Share
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("🛒 Customer Interaction Funnel")
        if funnel_df is not None and not funnel_df.empty:
            fig_funnel = go.Figure(go.Funnel(
                y=funnel_df["Stage"],
                x=funnel_df["Count"],
                textinfo="value+percent initial",
                marker={"color": ["#4285F4", "#34A853", "#FBBC05", "#EA4335"]}
            ))
            fig_funnel.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_funnel, use_container_width=True)

    with col2:
        st.subheader("📦 Product Category Breakdown")
        if category_summary is not None and not category_summary.empty:
            fig_cat = px.bar(
                category_summary,
                x="category",
                y="total_revenue",
                color="total_quantity",
                labels={"total_revenue": "Revenue ($)", "category": "Category", "total_quantity": "Units Sold"},
                color_continuous_scale="Tealgrn"
            )
            fig_cat.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown("---")

    # Section 2: Pricing Analysis
    st.subheader("💰 Product Pricing & Discount Distribution")
    col_p1, col_p2 = st.columns(2)

    with col_p1:
        if products_df is not None and not products_df.empty:
            fig_hist = px.histogram(
                products_df,
                x="base_price",
                color="category",
                nbins=40,
                title="Base Price Distribution by Category",
                labels={"base_price": "Base Price ($)"}
            )
            fig_hist.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_hist, use_container_width=True)

    with col_p2:
        events_df = data_context.get("events_df")
        if events_df is not None:
            purchases = events_df[events_df["event_type"] == "purchase"]
            sample_p = purchases.sample(min(2000, len(purchases)), random_state=42)
            fig_scatter = px.scatter(
                sample_p,
                x="discount_percent",
                y="quantity",
                color="city",
                title="Purchase Quantity vs Discount Percentage",
                labels={"discount_percent": "Discount (%)", "quantity": "Units Purchased"}
            )
            fig_scatter.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")

    # Section 3: SKU Leaderboards
    st.subheader("🏆 SKU Leaderboards")
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔥 Best-Sellers (Units)",
        "💎 Top Revenue SKUs",
        "👀 Most Viewed SKUs",
        "🔍 Most Searched SKUs"
    ])

    with tab1:
        st.dataframe(rankings.get("top_selling_qty"), use_container_width=True, hide_index=True)
    with tab2:
        st.dataframe(rankings.get("top_selling_rev"), use_container_width=True, hide_index=True)
    with tab3:
        st.dataframe(rankings.get("top_viewed"), use_container_width=True, hide_index=True)
    with tab4:
        st.dataframe(rankings.get("top_searched"), use_container_width=True, hide_index=True)
