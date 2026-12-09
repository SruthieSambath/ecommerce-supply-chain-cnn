"""
Dashboard Page 7: Decision Support System (DSS)
Synthesizes 1D CNN demand forecasts, inventory positions, and supply chain constraints
into executive decision matrices and automated procurement recommendations.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from typing import Dict, Any

from decision_support.recommendations import generate_dss_insights, format_dss_markdown_report


def render_decision_support_page(data_context: Dict[str, Any]):
    st.title("💡 Intelligent Decision Support System (DSS)")
    st.caption("AI-driven prescriptive analytics combining 1D CNN forecasts, stock levels, and procurement prioritization.")

    recs_df = data_context.get("recs_df")
    events_df = data_context.get("events_df")
    products_df = data_context.get("products_df")

    if recs_df is None or recs_df.empty:
        st.warning("Inventory recommendations data is not available.")
        return

    dss_summary = generate_dss_insights(recs_df, events_df, products_df)

    # Top Executive KPI Cards
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Replenishment Capital", f"${dss_summary['total_capital_required']:,.2f}")
    col2.metric("Total Recommended Units", f"{dss_summary['total_reorder_units']:,} units")
    col3.metric("Critical Action Items", len(dss_summary["top_priority_products"]), delta="Urgent POs", delta_color="inverse")

    st.markdown("---")

    # Section 1: Strategic Operational Directives
    st.subheader("📢 Strategic Operational Directives")
    for b in dss_summary["strategic_bulletins"]:
        if b["level"] == "CRITICAL":
            st.error(f"🚨 **{b['title']}**\n\n*Action Required:* {b['action']}")
        elif b["level"] == "WARNING":
            st.warning(f"⚠️ **{b['title']}**\n\n*Action Required:* {b['action']}")
        else:
            st.info(f"ℹ️ **{b['title']}**\n\n*Operational Strategy:* {b['action']}")

    st.markdown("---")

    # Section 2: Critical SKU Replenishment Prioritization Matrix
    st.subheader("⚡ Top Priority Replenishment SKUs (Urgent Purchase Orders)")
    st.write("Ranked by urgency score (predicted demand intensity, stockout gap, and lead time risk):")
    
    top_p = dss_summary["top_priority_products"]
    cols_display = [
        "product_id", "product_name", "category", "city",
        "available_stock", "predicted_daily_demand", "reorder_point",
        "recommended_order_quantity", "estimated_order_cost", "urgency_score"
    ]
    st.dataframe(top_p[cols_display], use_container_width=True, hide_index=True)

    st.markdown("---")

    # Section 3: City Balance and Category Capital Allocation
    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.subheader("🏙️ City Stock-to-Demand Balance")
        city_df = dss_summary["city_balance"]
        fig_bal = px.bar(
            city_df,
            x="city",
            y="stock_to_demand_ratio",
            color="low_stock_items",
            labels={"stock_to_demand_ratio": "Stock / Daily Demand Ratio", "city": "City Hub", "low_stock_items": "Low-Stock SKUs"},
            title="Logistics Buffer Ratio by Distribution Center"
        )
        fig_bal.update_layout(height=320, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_bal, use_container_width=True)

    with col_c2:
        st.subheader("💰 Capital Allocation by Category")
        cat_df = dss_summary["category_balance"]
        fig_pie = px.pie(
            cat_df,
            names="category",
            values="capital_required",
            title="Reorder Procurement Budget Breakdown",
            hole=0.4
        )
        fig_pie.update_layout(height=320, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")

    # Export Executive DSS Report
    st.subheader("📑 Export Executive Decision Report")
    md_report = format_dss_markdown_report(dss_summary)
    st.download_button(
        label="📥 Download DSS Executive Report (Markdown)",
        data=md_report,
        file_name="dss_executive_report.md",
        mime="text/markdown"
    )
