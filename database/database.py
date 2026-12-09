"""
Database Management Module
SQLite relational persistence for E-Commerce Logistics and Supply Chain Control.
Maintains relational tables for products, inventory, aggregated daily demand,
blockchain ledger entries, and decision support recommendations.
"""

import sqlite3
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import pandas as pd

from config.config import DATABASE_PATH

logger = logging.getLogger(__name__)


class SupplyChainDatabase:
    """
    Manages SQLite connection, schema definition, indexing, and transactional operations
    for the logistics supply chain control platform.
    """

    def __init__(self, db_path: Union[str, Path] = DATABASE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_database()

    def get_connection(self) -> sqlite3.Connection:
        """Create and return a new SQLite connection with foreign keys enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")  # Write-Ahead Logging for high concurrency
        return conn

    def init_database(self) -> None:
        """Create database tables and performance indexes if they do not exist."""
        conn = self.get_connection()
        try:
            with conn:
                cursor = conn.cursor()

                # 1. Products Table
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS products (
                    product_id TEXT PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    base_price REAL NOT NULL
                );
                """)

                # 2. Inventory Snapshot Table
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS inventory (
                    product_id TEXT NOT NULL,
                    city TEXT NOT NULL,
                    available_stock INTEGER NOT NULL,
                    snapshot_date TEXT NOT NULL,
                    PRIMARY KEY (product_id, city),
                    FOREIGN KEY (product_id) REFERENCES products (product_id) ON DELETE CASCADE
                );
                """)

                # 3. Aggregated Daily Demand Table
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS daily_demand (
                    product_id TEXT NOT NULL,
                    city TEXT NOT NULL,
                    date TEXT NOT NULL,
                    search_count INTEGER DEFAULT 0,
                    view_count INTEGER DEFAULT 0,
                    cart_count INTEGER DEFAULT 0,
                    purchase_count INTEGER DEFAULT 0,
                    purchase_quantity REAL DEFAULT 0.0,
                    avg_price REAL DEFAULT 0.0,
                    avg_discount REAL DEFAULT 0.0,
                    PRIMARY KEY (product_id, city, date),
                    FOREIGN KEY (product_id) REFERENCES products (product_id) ON DELETE CASCADE
                );
                """)

                # 4. Blockchain Ledger Table
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS blockchain_ledger (
                    block_index INTEGER PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    previous_hash TEXT NOT NULL,
                    nonce INTEGER NOT NULL,
                    block_hash TEXT NOT NULL,
                    transactions_count INTEGER NOT NULL,
                    transactions_json TEXT NOT NULL
                );
                """)

                # 5. Demand Forecasts Table
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS demand_forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id TEXT NOT NULL,
                    city TEXT NOT NULL,
                    forecast_date TEXT NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    predicted_demand REAL NOT NULL,
                    actual_demand REAL,
                    model_name TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (product_id) REFERENCES products (product_id)
                );
                """)

                # 6. Inventory Recommendations Table
                cursor.execute("""
                CREATE TABLE IF NOT EXISTS inventory_recommendations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id TEXT NOT NULL,
                    city TEXT NOT NULL,
                    current_stock INTEGER NOT NULL,
                    predicted_demand REAL NOT NULL,
                    reorder_point REAL NOT NULL,
                    safety_stock REAL NOT NULL,
                    eoq REAL,
                    stock_status TEXT NOT NULL,
                    recommended_order INTEGER NOT NULL,
                    generated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (product_id) REFERENCES products (product_id)
                );
                """)

                # Create Indexes for Fast Filtering and Joins
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_inventory_city ON inventory(city);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_demand_date ON daily_demand(date);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_demand_lookup ON daily_demand(product_id, city);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_forecast_lookup ON demand_forecasts(product_id, city, forecast_date);")
                conn.commit()
                logger.info("Database schema and indexes initialized at %s", self.db_path)
        finally:
            conn.close()

    def insert_products(self, df: pd.DataFrame) -> int:
        """Insert or replace products from a DataFrame."""
        required = ["product_id", "product_name", "category", "base_price"]
        clean_df = df[required].drop_duplicates(subset=["product_id"])
        conn = self.get_connection()
        try:
            with conn:
                clean_df.to_sql("products", conn, if_exists="replace", index=False)
                logger.info("Inserted %d products into database.", len(clean_df))
        finally:
            conn.close()
        return len(clean_df)

    def insert_inventory(self, df: pd.DataFrame) -> int:
        """Insert or replace inventory records from a DataFrame."""
        rename_map = {"date": "snapshot_date"}
        inv_df = df.rename(columns=rename_map)
        required = ["product_id", "city", "available_stock", "snapshot_date"]
        clean_df = inv_df[required].drop_duplicates(subset=["product_id", "city"])
        conn = self.get_connection()
        try:
            with conn:
                clean_df.to_sql("inventory", conn, if_exists="replace", index=False)
                logger.info("Inserted %d inventory rows into database.", len(clean_df))
        finally:
            conn.close()
        return len(clean_df)

    def insert_daily_demand(self, df: pd.DataFrame, if_exists: str = "replace") -> int:
        """Insert aggregated daily demand records."""
        conn = self.get_connection()
        try:
            with conn:
                df.to_sql("daily_demand", conn, if_exists=if_exists, index=False)
                logger.info("Inserted %d daily demand rows into database.", len(df))
        finally:
            conn.close()
        return len(df)

    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        """Execute a SQL query and return results as a Pandas DataFrame."""
        conn = self.get_connection()
        try:
            return pd.read_sql_query(sql, conn, params=params)
        finally:
            conn.close()

    def execute_non_query(self, sql: str, params: tuple = ()) -> int:
        """Execute INSERT, UPDATE, or DELETE and return rowcount."""
        conn = self.get_connection()
        try:
            with conn:
                cursor = conn.cursor()
                cursor.execute(sql, params)
                conn.commit()
                return cursor.rowcount
        finally:
            conn.close()

    def get_table_counts(self) -> Dict[str, int]:
        """Return row counts for all primary tables."""
        tables = ["products", "inventory", "daily_demand", "blockchain_ledger", "demand_forecasts", "inventory_recommendations"]
        counts = {}
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            for tbl in tables:
                try:
                    cursor.execute(f"SELECT COUNT(*) FROM {tbl};")
                    counts[tbl] = cursor.fetchone()[0]
                except Exception:
                    counts[tbl] = 0
        finally:
            conn.close()
        return counts
