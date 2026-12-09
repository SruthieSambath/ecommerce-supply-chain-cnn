"""
Master Streamlit Application Entrypoint
E-Commerce Big Data Logistics Supply Chain Control System
Based on Artificial Intelligence and Blockchain Using CNN
Reference: Hao Zhu (2025), Procedia Computer Science 259 (2025) 923-930
"""

import sys
import os
import logging
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    LOG_FORMAT, LOG_LEVEL, PRODUCTS_FILE, INVENTORY_FILE, EVENTS_FILE,
    DATABASE_PATH, SEQUENCE_LENGTH, FORECAST_HORIZON
)

# Setup Logging
logging.basicConfig(level=getattr(logging, LOG_LEVEL), format=LOG_FORMAT)
logger = logging.getLogger("scm_system")

from database.database import SupplyChainDatabase
from preprocessing.data_loader import load_products, load_inventory, load_events, validate_and_merge_datasets
from preprocessing.data_cleaning import clean_products_data, clean_inventory_data, clean_events_data
from preprocessing.feature_engineering import aggregate_daily_demand, build_continuous_time_series, TimeSeriesPreprocessor
from models.cnn_model import LOYO26DemandForecaster, HAS_TENSORFLOW
from models.train import train_cnn_forecaster
from models.predict import batch_predict_demand
from models.evaluation import evaluate_forecast_models, generate_evaluation_plots
from inventory.inventory_optimizer import generate_inventory_recommendations
from blockchain.blockchain import BlockchainLedger, Transaction
from analytics.analytics import (
    compute_overview_kpis, compute_conversion_funnel,
    compute_product_rankings, compute_category_and_city_breakdown
)

# Page Views
from dashboard.overview import render_overview_page
from dashboard.product_analytics import render_product_analytics_page
from dashboard.inventory import render_inventory_page
from dashboard.forecasting import render_forecasting_page
from dashboard.logistics import render_logistics_page
from dashboard.blockchain import render_blockchain_page
from dashboard.decision_support import render_decision_support_page

# Set Page Configuration
st.set_page_config(
    page_title="AI & Blockchain Supply Chain Control",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data(show_spinner="Loading and preprocessing e-commerce datasets...")
def load_and_preprocess_all_data():
    """Cached pipeline for dataset loading, sanitization, and feature aggregation."""
    # 1. Load Raw Datasets
    products_raw = load_products(PRODUCTS_FILE)
    inventory_raw = load_inventory(INVENTORY_FILE)
    events_raw = load_events(EVENTS_FILE)

    # 2. Data Cleaning
    products_clean = clean_products_data(products_raw)
    inventory_clean = clean_inventory_data(inventory_raw)
    events_clean = clean_events_data(events_raw)

    # 3. Validation & Referential Integrity
    validation_report = validate_and_merge_datasets(products_clean, inventory_clean, events_clean)

    # 4. Aggregation and Continuous Grid Generation
    daily_demand_df = aggregate_daily_demand(events_clean, products_clean)
    continuous_df = build_continuous_time_series(daily_demand_df, products_clean)

    # 5. Core Analytics Computations (computed over ALL 1,000,000 events!)
    kpis = compute_overview_kpis(events_clean, products_clean, inventory_clean)
    funnel_df = compute_conversion_funnel(events_clean)
    rankings = compute_product_rankings(events_clean, products_clean, top_n=10)
    category_summary, city_summary = compute_category_and_city_breakdown(events_clean, products_clean)

    # Compact summaries for cloud RAM efficiency (keeps full 1M-event accuracy while freeing ~500 MB RAM)
    total_events_count = len(events_clean)
    event_counts_df = events_clean["event_type"].value_counts().reset_index()
    event_counts_df.columns = ["Event Type", "Count"]
    purchases_only = events_clean[events_clean["event_type"] == "purchase"]
    purchase_sample_df = purchases_only.sample(min(2000, len(purchases_only)), random_state=42).copy()
    blockchain_seed_df = purchases_only.head(25).copy()

    # 6. Database Storage Synchronization
    try:
        db = SupplyChainDatabase(DATABASE_PATH)
        db.insert_products(products_clean)
        db.insert_inventory(inventory_clean)
        db.insert_daily_demand(daily_demand_df.head(50000))  # Seed primary active demand
    except Exception as e:
        logger.warning("Database sync error (non-fatal): %s", e)

    del events_raw, events_clean, purchases_only
    import gc
    gc.collect()

    return {
        "products_df": products_clean,
        "inventory_df": inventory_clean,
        "events_df": purchase_sample_df,
        "total_events_count": total_events_count,
        "event_counts_df": event_counts_df,
        "blockchain_seed_df": blockchain_seed_df,
        "validation_report": validation_report,
        "daily_demand_df": daily_demand_df,
        "continuous_df": continuous_df,
        "kpis": kpis,
        "funnel_df": funnel_df,
        "rankings": rankings,
        "category_summary": category_summary,
        "city_summary": city_summary
    }


@st.cache_resource(show_spinner="Training 1D CNN Demand Forecaster on chronological data...")
def initialize_and_train_forecaster(_continuous_df: pd.DataFrame):
    """Cached resource pipeline to train and evaluate the 1D CNN demand model."""
    preprocessor = TimeSeriesPreprocessor(sequence_length=SEQUENCE_LENGTH, forecast_horizon=FORECAST_HORIZON)
    data_dict = preprocessor.fit_transform_chronological(_continuous_df)

    forecaster, history = train_cnn_forecaster(data_dict, epochs=15, batch_size=64)
    preprocessor.save()

    eval_results = evaluate_forecast_models(
        forecaster=forecaster,
        preprocessor=preprocessor,
        X_test=data_dict["X_test"],
        y_test=data_dict["y_test"]
    )
    generate_evaluation_plots(eval_results, history)

    # Batch forecasts for active pairs
    active_pairs = _continuous_df[["product_id", "city"]].drop_duplicates().head(5000)
    predictions_df = batch_predict_demand(forecaster, preprocessor, _continuous_df, active_pairs)

    return {
        "forecaster": forecaster,
        "preprocessor": preprocessor,
        "eval_results": eval_results,
        "history": history,
        "predictions_df": predictions_df
    }


@st.cache_resource(show_spinner="Initializing Blockchain Transaction Ledger...")
def initialize_blockchain_ledger(_events_df: pd.DataFrame):
    """Cached initialization of the blockchain transaction ledger seeded with recent orders."""
    ledger = BlockchainLedger(difficulty=1)
    
    # Seed with sample verified purchase events from dataset
    purchases = _events_df[_events_df["event_type"] == "purchase"].head(25)
    for _, p in purchases.iterrows():
        tx = Transaction(
            tx_id=str(p["event_id"]),
            tx_type="PURCHASE",
            product_id=str(p["product_id"]),
            city=str(p["city"]),
            quantity=float(p["quantity"]),
            timestamp=float(pd.to_datetime(p["timestamp"]).timestamp()),
            details={"price": float(p["price"]), "discount": float(p["discount_percent"])}
        )
        ledger.add_transaction(tx)
        if len(ledger.pending_transactions) >= 5:
            ledger.mine_pending_transactions()

    # Mine remaining
    if ledger.pending_transactions:
        ledger.mine_pending_transactions()

    return ledger


def main():
    # Load all system components
    with st.spinner("Initializing Supply Chain Control System..."):
        data = load_and_preprocess_all_data()
        ml_context = initialize_and_train_forecaster(data["continuous_df"])
        ledger = initialize_blockchain_ledger(data["blockchain_seed_df"])

    # Build recommendations
    recs_df = generate_inventory_recommendations(
        inventory_df=data["inventory_df"],
        predictions_df=ml_context["predictions_df"],
        products_df=data["products_df"]
    )

    # Master Application Context
    app_context = {
        **data,
        **ml_context,
        "blockchain_ledger": ledger,
        "recs_df": recs_df
    }

    # Sidebar Navigation
    st.sidebar.image("https://img.icons8.com/fluency/96/supply-chain.png", width=70)
    st.sidebar.title("SCM Control")
    st.sidebar.caption("AI & Blockchain Control System")

    selected_page = st.sidebar.radio(
        "Navigate Modules",
        options=[
            "🏠 Dashboard Overview",
            "🏷️ Product Analytics",
            "📦 Inventory Management",
            "🤖 CNN Demand Forecasting",
            "🚚 Logistics Analytics",
            "🔗 Blockchain Verification",
            "💡 Decision Support"
        ],
        index=0
    )

    st.sidebar.markdown("---")
    st.sidebar.write("**System Status:**")
    st.sidebar.success("🟢 Real-Time Engine Active")
    st.sidebar.info(f"📊 Events: **{data.get('total_events_count', len(data['events_df'])):,}**\n\n📦 SKUs: **{len(data['products_df']):,}**")
    
    st.sidebar.caption("M.Sc. Data Science Research Implementation · Hao Zhu (2025)")

    # Route to selected page
    if selected_page == "🏠 Dashboard Overview":
        render_overview_page(app_context)
    elif selected_page == "🏷️ Product Analytics":
        render_product_analytics_page(app_context)
    elif selected_page == "📦 Inventory Management":
        render_inventory_page(app_context)
    elif selected_page == "🤖 CNN Demand Forecasting":
        render_forecasting_page(app_context)
    elif selected_page == "🚚 Logistics Analytics":
        render_logistics_page(app_context)
    elif selected_page == "🔗 Blockchain Verification":
        render_blockchain_page(app_context)
    elif selected_page == "💡 Decision Support":
        render_decision_support_page(app_context)


if __name__ == "__main__":
    main()
