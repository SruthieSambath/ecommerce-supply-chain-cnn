"""
Blockchain-Based Transaction Integrity Module
Implements lightweight cryptographic hash-chain verification for supply chain transaction records.
Based on Eq (3) in Hao Zhu (2025): H(m) = digest(m) using SHA-256.

DISCLAIMER:
This module provides a local cryptographic hash-chain simulation for demonstration and auditing.
It does not constitute a distributed consensus network (such as Ethereum or Hyperledger Fabric)
nor does it provide distributed Byzantine fault tolerance.
"""

import time
import json
import hashlib
import logging
from typing import List, Dict, Any, Optional, Tuple, Union

from config.config import BLOCKCHAIN_DIFFICULTY, BLOCK_TX_CAPACITY, GENESIS_PREV_HASH

logger = logging.getLogger(__name__)


class Transaction:
    """Encapsulates a supply chain event transaction."""

    def __init__(
        self,
        tx_id: str,
        tx_type: str,  # 'PURCHASE', 'STOCK_UPDATE', 'REORDER', 'SHIPMENT'
        product_id: str,
        city: str,
        quantity: float,
        timestamp: Optional[float] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        self.tx_id = tx_id
        self.tx_type = tx_type.upper()
        self.product_id = product_id
        self.city = city
        self.quantity = float(quantity)
        self.timestamp = timestamp if timestamp is not None else time.time()
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tx_id": self.tx_id,
            "tx_type": self.tx_type,
            "product_id": self.product_id,
            "city": self.city,
            "quantity": self.quantity,
            "timestamp": self.timestamp,
            "details": self.details
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Transaction":
        return cls(
            tx_id=data["tx_id"],
            tx_type=data["tx_type"],
            product_id=data["product_id"],
            city=data["city"],
            quantity=data["quantity"],
            timestamp=data["timestamp"],
            details=data.get("details", {})
        )

    def __repr__(self) -> str:
        return f"<Tx {self.tx_id} [{self.tx_type}] {self.product_id} @ {self.city} qty={self.quantity}>"


class Block:
    """
    Individual block in the supply chain ledger.
    Implements SHA-256 digest calculation: H(m) = digest(m)
    """

    def __init__(
        self,
        index: int,
        transactions: List[Dict[str, Any]],
        previous_hash: str,
        timestamp: Optional[float] = None,
        nonce: int = 0,
        block_hash: Optional[str] = None
    ):
        self.index = index
        self.timestamp = timestamp if timestamp is not None else time.time()
        self.transactions = transactions
        self.previous_hash = previous_hash
        self.nonce = nonce
        self.hash = block_hash if block_hash is not None else self.calculate_hash()

    def calculate_hash(self) -> str:
        """
        Cryptographic hash function (Eq 3 in paper):
        H(m) = SHA-256(canonical_json(m))
        """
        block_content = {
            "index": self.index,
            "timestamp": self.timestamp,
            "transactions": self.transactions,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce
        }
        # Strict deterministic serialization
        encoded = json.dumps(block_content, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def mine_block(self, difficulty: int = BLOCKCHAIN_DIFFICULTY) -> None:
        """
        Proof-of-work simulation: increments nonce until hash satisfies prefix difficulty.
        """
        target = "0" * difficulty
        while not self.hash.startswith(target):
            self.nonce += 1
            self.hash = self.calculate_hash()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "timestamp": self.timestamp,
            "transactions": self.transactions,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce,
            "hash": self.hash
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Block":
        return cls(
            index=data["index"],
            transactions=data["transactions"],
            previous_hash=data["previous_hash"],
            timestamp=data["timestamp"],
            nonce=data["nonce"],
            block_hash=data["hash"]
        )


class BlockchainLedger:
    """
    Manages the chain of blocks, pending transaction memory pool,
    block mining, cryptographic verification, and tamper detection.
    """

    def __init__(self, difficulty: int = BLOCKCHAIN_DIFFICULTY):
        self.difficulty = difficulty
        self.chain: List[Block] = []
        self.pending_transactions: List[Dict[str, Any]] = []
        self.create_genesis_block()

    def create_genesis_block(self) -> None:
        """Initializes the immutable Genesis Block (index 0)."""
        genesis_tx = [{
            "tx_id": "GENESIS_0000",
            "tx_type": "INITIALIZATION",
            "product_id": "SYSTEM",
            "city": "ROOT",
            "quantity": 0,
            "timestamp": time.time(),
            "details": {"description": "Supply Chain Control Genesis Block"}
        }]
        genesis_block = Block(
            index=0,
            transactions=genesis_tx,
            previous_hash=GENESIS_PREV_HASH,
            nonce=0
        )
        genesis_block.mine_block(self.difficulty)
        self.chain.append(genesis_block)
        logger.info("Genesis Block created: Hash=%s", genesis_block.hash)

    @property
    def latest_block(self) -> Block:
        return self.chain[-1]

    def add_transaction(self, tx: Union[Transaction, Dict[str, Any]]) -> int:
        """Adds a transaction to the pending transaction pool."""
        tx_dict = tx.to_dict() if isinstance(tx, Transaction) else tx
        self.pending_transactions.append(tx_dict)
        return len(self.pending_transactions)

    def mine_pending_transactions(self) -> Optional[Block]:
        """
        Packages pending transactions into a new Block and computes valid proof-of-work.
        """
        if not self.pending_transactions:
            return None

        # Take up to BLOCK_TX_CAPACITY
        batch = self.pending_transactions[:BLOCK_TX_CAPACITY]
        self.pending_transactions = self.pending_transactions[BLOCK_TX_CAPACITY:]

        new_block = Block(
            index=len(self.chain),
            transactions=batch,
            previous_hash=self.latest_block.hash,
            nonce=0
        )
        new_block.mine_block(self.difficulty)
        self.chain.append(new_block)
        logger.info("Mined Block #%d with %d txs. Hash=%s", new_block.index, len(batch), new_block.hash)
        return new_block

    def is_chain_valid(self) -> Tuple[bool, Optional[str], Optional[int]]:
        """
        Validates entire blockchain integrity:
        1. Confirms each block's cryptographic hash: H(m) == block.hash
        2. Confirms previous_hash chain links: block[i].previous_hash == block[i-1].hash
        3. Confirms proof-of-work difficulty requirement
        """
        target = "0" * self.difficulty
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            prev = self.chain[i - 1]

            # Verify recalculation of cryptographic digest
            if current.hash != current.calculate_hash():
                msg = f"Block #{current.index} hash mismatch! Data has been modified."
                return False, msg, current.index

            # Verify cryptographic link to previous block
            if current.previous_hash != prev.hash:
                msg = f"Block #{current.index} previous_hash link broken! Previous block was altered."
                return False, msg, current.index

            # Verify proof of work
            if not current.hash.startswith(target):
                msg = f"Block #{current.index} proof-of-work invalid for difficulty {self.difficulty}."
                return False, msg, current.index

        return True, "Blockchain verification succeeded: Ledger is intact and untampered.", None

    def simulate_tampering(self, block_index: int, field_to_alter: str = "quantity", new_val: Any = 999999) -> Dict[str, Any]:
        """
        Tamper Demonstration Tool:
        Alters an existing transaction inside a previously mined block without re-mining.
        Shows how cryptographic SHA-256 digest immediately detects corruption.
        """
        if block_index <= 0 or block_index >= len(self.chain):
            return {"status": "error", "message": f"Invalid block index: {block_index}. Must be between 1 and {len(self.chain) - 1}."}

        target_block = self.chain[block_index]
        if not target_block.transactions:
            return {"status": "error", "message": "Target block has no transactions to tamper."}

        # Modify first transaction in the block
        orig_val = target_block.transactions[0].get(field_to_alter)
        target_block.transactions[0][field_to_alter] = new_val

        # Test verification
        valid, reason, corrupted_idx = self.is_chain_valid()

        return {
            "status": "tampered",
            "block_index": block_index,
            "field": field_to_alter,
            "original_value": orig_val,
            "tampered_value": new_val,
            "is_valid_after_tampering": valid,
            "detected_error": reason,
            "corrupted_block_index": corrupted_idx
        }

    def repair_chain_remining(self) -> None:
        """Re-mines all blocks from the corrupted index onward (demonstrating computational cost)."""
        target = "0" * self.difficulty
        for i in range(1, len(self.chain)):
            self.chain[i].previous_hash = self.chain[i - 1].hash
            self.chain[i].nonce = 0
            self.chain[i].hash = self.chain[i].calculate_hash()
            self.chain[i].mine_block(self.difficulty)
        logger.info("Blockchain repaired through re-mining.")

    def to_list_of_dicts(self) -> List[Dict[str, Any]]:
        return [b.to_dict() for b in self.chain]
