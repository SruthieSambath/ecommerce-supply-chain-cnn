"""
Dashboard Page 6: Blockchain Transaction Integrity
Cryptographic hash-chain verification explorer based on Hao Zhu (2025) Eq (3): H(m) = digest(m).
Features ledger block inspection, proof-of-work status, chain verification,
and live interactive tamper-detection simulation.
"""

import streamlit as st
import pandas as pd
import json
from typing import Dict, Any

from blockchain.blockchain import BlockchainLedger


def render_blockchain_page(data_context: Dict[str, Any]):
    st.title("🔗 Blockchain Transaction Integrity Verification")
    st.caption("Cryptographic proof of immutability and tamper detection for supply chain transaction logs.")

    st.info("ℹ️ **Blockchain Architecture Note:** This module implements a local cryptographic hash-chain simulation using SHA-256 (Eq 3 in Hao Zhu 2025). It demonstrates data immutability and tamper-detection without claiming distributed Byzantine consensus.")

    ledger: BlockchainLedger = data_context.get("blockchain_ledger")
    if ledger is None:
        st.warning("Blockchain ledger is not initialized.")
        return

    # Section 1: Chain Integrity Status Banner
    is_valid, reason, corrupted_idx = ledger.is_chain_valid()
    if is_valid:
        st.success(f"✅ **LEDGER STATUS: VALID & IMMUTABLE** — {reason}")
    else:
        st.error(f"❌ **LEDGER TAMPERING DETECTED!** — Corrupted at Block #{corrupted_idx}: {reason}")

    # Top Blockchain Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Mined Blocks", len(ledger.chain))
    col2.metric("Total Ledger Transactions", sum(len(b.transactions) for b in ledger.chain))
    col3.metric("Mining Difficulty", f"{ledger.difficulty} Leading Zeros")
    col4.metric("Pending Transactions", len(ledger.pending_transactions))

    st.markdown("---")

    # Section 2: Interactive Tamper Detection Simulation
    st.subheader("🛡️ Interactive Tamper Detection Simulator")
    st.write("Demonstrates how modifying a historical transaction inside a block breaks cryptographic hash links.")

    t_col1, t_col2, t_col3, t_col4 = st.columns([2, 2, 2, 1.5])
    with t_col1:
        target_block_idx = st.selectbox(
            "Select Block to Tamper",
            options=list(range(1, len(ledger.chain))) if len(ledger.chain) > 1 else [0]
        )
    with t_col2:
        field_to_modify = st.selectbox("Transaction Field to Alter", options=["quantity", "tx_type", "city"])
    with t_col3:
        fake_value = st.text_input("Malicious Value", value="999999")
    with t_col4:
        st.write("")
        st.write("")
        tamper_btn = st.button("Inject Tampering", type="primary")

    if tamper_btn and target_block_idx > 0:
        val_parsed = float(fake_value) if field_to_modify == "quantity" else fake_value
        tamper_res = ledger.simulate_tampering(target_block_idx, field_to_modify, val_parsed)
        st.warning(f"⚠️ **Injected Modification into Block #{target_block_idx}!** Changed `{field_to_modify}` to `{fake_value}`.")
        st.error(f"Detection Engine Output: {tamper_res['detected_error']}")
        st.rerun()

    repair_btn = st.button("🔧 Repair & Re-mine Blockchain", help="Re-computes cryptographic proof-of-work across the ledger.")
    if repair_btn:
        ledger.repair_chain_remining()
        st.success("Blockchain successfully re-mined and cryptographic consistency restored.")
        st.rerun()

    st.markdown("---")

    # Section 3: Block Explorer
    st.subheader("🔍 Blockchain Ledger Block Explorer")
    block_dicts = ledger.to_list_of_dicts()

    for b in reversed(block_dicts):
        with st.expander(f"📦 Block #{b['index']} · Hash: {b['hash'][:16]}... · Nonce: {b['nonce']}", expanded=(b['index'] == len(block_dicts) - 1)):
            bc1, bc2 = st.columns(2)
            with bc1:
                st.write(f"**Block Index:** #{b['index']}")
                st.write(f"**Timestamp:** {b['timestamp']}")
                st.write(f"**Nonce:** {b['nonce']}")
            with bc2:
                st.write(f"**Current Hash:** `{b['hash']}`")
                st.write(f"**Previous Hash:** `{b['previous_hash']}`")
                st.write(f"**Transaction Count:** {len(b['transactions'])}")

            st.write("**Transactions Ledger:**")
            st.json(b["transactions"])
