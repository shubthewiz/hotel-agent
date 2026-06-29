"""
RAG storage layer — MySQL backend.
Public API is identical to the old ChromaDB version:
  initialize_rag()        → build + index documents (idempotent)
  retrieve(query, n)      → list[str] of top-n matching document texts
  _get_collection()       → used by /db route only; returns a duck-typed object
"""

import json
import struct
import pymysql
import pymysql.cursors
import numpy as np
from sentence_transformers import SentenceTransformer
from data import PRICING_DATA

# ── Config ────────────────────────────────────────────────────────────────────

DB_CFG = dict(host="127.0.0.1", port=3306, user="root",
              password="root", database="hotel_rag",
              charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)

_model: SentenceTransformer = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _conn():
    return pymysql.connect(**DB_CFG)


def _embed(text: str) -> bytes:
    vec = _get_model().encode(text, normalize_embeddings=True)
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack(blob: bytes) -> np.ndarray:
    n = len(blob) // 4
    return np.array(struct.unpack(f"{n}f", blob), dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))   # both already L2-normalised


# ── Document builder (same as before) ────────────────────────────────────────

def _build_documents():
    docs, ids, metadatas = [], [], []

    for state, data in PRICING_DATA.items():
        for category, p in data["categories"].items():
            ep = p["ep"]
            if ep is None:
                text = (
                    f"{state} {category}: Room rates not currently available. "
                    f"Vehicle hire from {state} is still possible."
                )
            else:
                parts = [
                    f"{state} {category} hotel — room rates per room per night for 2 guests (all taxes included).",
                    f"EP (room only): ₹{ep}.",
                ]
                if p["cp_addon"] is not None:
                    parts.append(f"CP (room + breakfast): ₹{ep + p['cp_addon']}.")
                if p["map_addon"] is not None:
                    parts.append(f"MAP (breakfast + one major meal): ₹{ep + p['map_addon']}.")
                if p["ap_addon"] is not None:
                    parts.append(f"AP (all meals included): ₹{ep + p['ap_addon']}.")
                if p["extra_person"] is not None:
                    parts.append(f"Extra guest beyond 2 per room: ₹{p['extra_person']} per night.")
                parts.append("Rooms are charged per night = trip days − 1.")
                text = " ".join(parts)

            doc_id = f"{state}_{category}".replace(" ", "_")
            docs.append(text)
            ids.append(doc_id)
            metadatas.append({"state": state, "category": category, "type": "room"})

        if data["vehicles"]:
            vehicle_parts = [f"{v}: ₹{price:,}/day" for v, price in data["vehicles"].items()]
            text = (
                f"{state} vehicle hire rates (per day, charged for every trip day): "
                f"{', '.join(vehicle_parts)}."
            )
            docs.append(text)
            ids.append(f"{state}_vehicles")
            metadatas.append({"state": state, "type": "vehicle"})

    return docs, ids, metadatas


# ── Write: upsert into MySQL ──────────────────────────────────────────────────

def _upsert(doc_id: str, document: str, metadata: dict, embedding: bytes):
    with _conn() as con:
        with con.cursor() as cur:
            cur.execute("""
                INSERT INTO rag_documents (doc_id, document, metadata, embedding)
                VALUES (%s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    document  = VALUES(document),
                    metadata  = VALUES(metadata),
                    embedding = VALUES(embedding)
            """, (doc_id, document, json.dumps(metadata), embedding))
        con.commit()


# ── Read: cosine similarity search ───────────────────────────────────────────

def _query(query_text: str, n_results: int = 4):
    q_vec = _unpack(_embed(query_text))

    with _conn() as con:
        with con.cursor() as cur:
            cur.execute("SELECT doc_id, document, metadata, embedding FROM rag_documents")
            rows = cur.fetchall()

    if not rows:
        return {"ids": [[]], "documents": [[]], "metadatas": [[]]}

    scored = []
    for row in rows:
        d_vec = _unpack(row["embedding"])
        score = _cosine(q_vec, d_vec)
        scored.append((score, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:n_results]

    return {
        "ids":       [[r["doc_id"]                          for _, r in top]],
        "documents": [[r["document"]                        for _, r in top]],
        "metadatas": [[json.loads(r["metadata"] or "{}")    for _, r in top]],
    }


# ── Public API (identical signatures to ChromaDB version) ────────────────────

def initialize_rag():
    with _conn() as con:
        with con.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM rag_documents")
            count = cur.fetchone()["n"]

    if count > 0:
        print(f"[RAG] MySQL — loaded {count} existing documents")
        return

    docs, ids, metadatas = _build_documents()
    print(f"[RAG] Embedding and indexing {len(docs)} documents into MySQL…")
    for doc_id, document, metadata in zip(ids, docs, metadatas):
        emb = _embed(document)
        _upsert(doc_id, document, metadata, emb)
    print(f"[RAG] Done — {len(docs)} documents indexed")


def retrieve(query: str, n_results: int = 4) -> list[str]:
    result = _query(query, n_results)
    return result["documents"][0] if result["documents"] else []


# ── Shim for /db viewer route in app.py ──────────────────────────────────────

class _MySQLCollection:
    """Duck-types the ChromaDB collection object used in app.py's /db route."""

    def count(self) -> int:
        with _conn() as con:
            with con.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS n FROM rag_documents")
                return cur.fetchone()["n"]

    def get(self, include=None) -> dict:
        with _conn() as con:
            with con.cursor() as cur:
                cur.execute("SELECT doc_id, document, metadata FROM rag_documents ORDER BY doc_id")
                rows = cur.fetchall()
        return {
            "ids":       [r["doc_id"]                       for r in rows],
            "documents": [r["document"]                     for r in rows],
            "metadatas": [json.loads(r["metadata"] or "{}") for r in rows],
        }


_collection_instance = None

def _get_collection() -> _MySQLCollection:
    global _collection_instance
    if _collection_instance is None:
        _collection_instance = _MySQLCollection()
    return _collection_instance
