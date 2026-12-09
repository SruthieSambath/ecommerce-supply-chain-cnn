"""Inventory package."""
from .inventory_optimizer import (
    calculate_safety_stock, calculate_reorder_point, calculate_eoq,
    calculate_inventory_cost, generate_inventory_recommendations,
    identify_intercity_transfers
)
