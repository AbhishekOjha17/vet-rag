#!/usr/bin/env python3
"""
Streamlit Veterinary Diagnostic Assistant
Final version with:
- Local BM25 (.pkl) retrieval
- Follow-up questions before second retrieval
- Dense retrieval
- Explicit visible Memgraph retrieval
- RRF fusion
- Cross-encoder reranking
- Gemini final answer
- Full retrieval debug output

Run:
    streamlit run app.py
"""

import os
import re
import json
import yaml
import math
import pickle
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set

import streamlit as st
import numpy as np

# Dense retrieval
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F

# Graph (Memgraph / Neo4j-compatible bolt)
from neo4j import GraphDatabase

# Reranking
from sentence_transformers import CrossEncoder

# LLM
import google.generativeai as genai


# ============================================================
# Configuration
# ============================================================

CONFIG_PATH = "config.yaml"


def load_config() -> Dict[str, Any]:
    config_file = Path(CONFIG_PATH)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")
    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# Utility
# ============================================================

def safe_preview(text: str, n: int = 220) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text[:n] + ("..." if len(text) > n else "")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def render_results_table(results: List[Dict[str, Any]], title: str, key: str):
    st.subheader(title)
    if not results:
        st.info("No results.")
        return

    display_rows = []
    for i, r in enumerate(results, 1):
        display_rows.append({
            "rank": i,
            "element_id": r.get("element_id", ""),
            "score": round(float(r.get("score", 0.0)), 6),
            "source": r.get("source", ""),
            "page": r.get("page", ""),
            "type": r.get("type", ""),
            "section_title": r.get("section_title", ""),
            "preview": safe_preview(r.get("text", ""), 160),
        })
    st.dataframe(display_rows, use_container_width=True, key=key)


# ============================================================
# Embedding model
# ============================================================

class Embedder:
    def __init__(self, model_name: str, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str], max_length: int = 512) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}
        out = self.model(**batch)

        # Mean pooling
        token_embeddings = out.last_hidden_state
        attention_mask = batch["attention_mask"]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1) / torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy().astype(np.float32)


# ============================================================
# Local BM25 Retriever
# Expected pickle structure:
# {
#   "bm25": <rank_bm25.BM25Okapi object>,
#   "documents": [
#       {
#           "element_id": "...",
#           "text": "...",
#           "page": 1,
#           "type": "NarrativeText",
#           "section_title": "...",
#           "section_path": "...",
#           ...
#       },
#       ...
#   ]
# }
# ============================================================

class LocalBM25Retriever:
    def __init__(self, pkl_path: str):
        self.pkl_path = pkl_path
        self.bm25 = None
        self.documents: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        if not Path(self.pkl_path).exists():
            raise FileNotFoundError(f"BM25 pickle not found: {self.pkl_path}")

        with open(self.pkl_path, "rb") as f:
            data = pickle.load(f)

        self.bm25 = data["bm25"]
        self.documents = data["documents"]

    def retrieve(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        tokens = normalize_text(query).split()
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        if len(scores) == 0:
            return []

        ranked_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in ranked_idx:
            doc = self.documents[int(idx)]
            results.append({
                "element_id": doc.get("element_id", f"bm25_{idx}"),
                "text": doc.get("text", ""),
                "page": doc.get("page"),
                "type": doc.get("type", ""),
                "section_title": doc.get("section_title", ""),
                "section_path": doc.get("section_path", ""),
                "score": float(scores[idx]),
                "source": "bm25",
                "metadata": doc
            })
        return results

    def get_doc_by_id(self, element_id: str) -> Optional[Dict[str, Any]]:
        for d in self.documents:
            if d.get("element_id") == element_id:
                return d
        return None


# ============================================================
# Dense Retriever (Qdrant)
# Assumes payload contains:
# element_id, text, page, type, section_title, section_path
# ============================================================

class DenseRetriever:
    def __init__(self, client: QdrantClient, collection_name: str, embedder: Embedder):
        self.client = client
        self.collection_name = collection_name
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        query_vec = self.embedder.encode([query])[0].tolist()

        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vec,
            limit=top_k,
            with_payload=True
        )

        results = []
        for hit in search_result:
            payload = hit.payload or {}
            results.append({
                "element_id": payload.get("element_id", str(hit.id)),
                "text": payload.get("text", ""),
                "page": payload.get("page"),
                "type": payload.get("type", ""),
                "section_title": payload.get("section_title", ""),
                "section_path": payload.get("section_path", ""),
                "score": float(hit.score),
                "source": "dense",
                "metadata": payload
            })
        return results


# ============================================================
# Memgraph / Neo4j Graph Retriever
# Assumes graph has Element and Section nodes with:
# (:Element {element_id, text, page, type})
# (:Section {section_id, title, level})
#
# relations like:
# (e:Element)-[:BELONGS_TO]->(s:Section)
# (s)-[:HAS_PARENT]->(ps:Section)
# (e)-[:NEXT]->(n:Element)
# (prev:Element)-[:NEXT]->(e)
# (e)-[:SPATIAL_NEAR]->(near:Element)   optional
#
# Modify Cypher if your schema differs.
# ============================================================

class GraphRetriever:
    def __init__(self, driver):
        self.driver = driver

    def retrieve_related(
        self,
        candidate_ids: List[str],
        top_k: int = 30
    ) -> Tuple[List[Dict[str, Any]], str]:
        cypher = """
        UNWIND $candidate_ids AS cid
        MATCH (e:Element {element_id: cid})

        OPTIONAL MATCH (e)-[:BELONGS_TO]->(s:Section)
        OPTIONAL MATCH (s)-[:HAS_PARENT*0..3]->(ancestor:Section)

        OPTIONAL MATCH (s)<-[:BELONGS_TO]-(sib:Element)
        WHERE sib.element_id <> e.element_id

        OPTIONAL MATCH (e)-[:NEXT]->(nxt:Element)
        OPTIONAL MATCH (prv:Element)-[:NEXT]->(e)

        OPTIONAL MATCH (e)-[:SPATIAL_NEAR]->(near:Element)

        WITH e, s,
             collect(DISTINCT ancestor)[0..4] AS ancestors,
             collect(DISTINCT sib)[0..5] AS siblings,
             collect(DISTINCT nxt)[0..2] AS nexts,
             collect(DISTINCT prv)[0..2] AS prevs,
             collect(DISTINCT near)[0..3] AS nears

        WITH e, s,
             ancestors,
             siblings + nexts + prevs + nears AS related_nodes

        UNWIND related_nodes AS rel
        WITH e, s, ancestors, rel
        WHERE rel IS NOT NULL

        RETURN DISTINCT
            rel.element_id AS element_id,
            rel.text AS text,
            rel.page AS page,
            rel.type AS type,
            s.title AS section_title,
            [a IN ancestors WHERE a IS NOT NULL | a.title] AS section_path_titles
        LIMIT $top_k
        """

        rows: List[Dict[str, Any]] = []
        with self.driver.session() as session:
            result = session.run(cypher, {
                "candidate_ids": candidate_ids,
                "top_k": top_k
            })
            rows = result.data()

        results = []
        for row in rows:
            section_path_titles = row.get("section_path_titles") or []
            results.append({
                "element_id": row.get("element_id", ""),
                "text": row.get("text", ""),
                "page": row.get("page"),
                "type": row.get("type", ""),
                "section_title": row.get("section_title", ""),
                "section_path": " > ".join([x for x in section_path_titles if x]),
                "score": 0.15,   # graph base score
                "source": "graph",
                "metadata": row
            })

        return results, cypher


# ============================================================
# RRF
# ============================================================

def reciprocal_rank_fusion(
    ranked_lists: List[List[Dict[str, Any]]],
    k: int = 60
) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = {}
    best_obj: Dict[str, Dict[str, Any]] = {}
    source_map: Dict[str, Set[str]] = {}

    for lst in ranked_lists:
        for rank, item in enumerate(lst, start=1):
            doc_id = item["element_id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
            if doc_id not in best_obj:
                best_obj[doc_id] = dict(item)
            source_map.setdefault(doc_id, set()).add(item.get("source", ""))

    fused = []
    for doc_id, score in scores.items():
        obj = dict(best_obj[doc_id])
        obj["score"] = float(score)
        obj["source"] = ",".join(sorted(source_map.get(doc_id, set())))
        fused.append(obj)

    fused.sort(key=lambda x: x["score"], reverse=True)
    return fused


# ============================================================
# Follow-up logic
# ============================================================

def needs_followup(query: str, bm25_results: List[Dict[str, Any]]) -> bool:
    q = normalize_text(query)
    if len(q.split()) <= 3:
        return True

    if len(bm25_results) < 3:
        return True

    unique_sections = {r.get("section_title", "") for r in bm25_results[:5] if r.get("section_title")}
    if len(unique_sections) >= 4:
        return True

    return False


def generate_followup_questions(query: str) -> List[str]:
    q = normalize_text(query)
    questions = []

    species_terms = ["dog", "cat", "cow", "horse", "goat", "sheep", "puppy", "kitten", "canine", "feline"]
    if not any(term in q for term in species_terms):
        questions.append("Which animal species is this about?")

    questions.append("How long has this been happening?")
    questions.append("What are the main symptoms besides this?")
    questions.append("Is the animal eating, drinking, and active normally?")
    questions.append("Any emergency signs like pale gums, collapse, trouble breathing, seizures, severe bleeding, or bloating?")

    return questions[:3]


def build_refined_query(original_query: str, followup_answers: Dict[str, str]) -> str:
    parts = [original_query.strip()]
    for q, a in followup_answers.items():
        if a and a.strip():
            parts.append(f"{q} {a.strip()}")
    return " | ".join(parts)


# ============================================================
# Reranker
# ============================================================

class Reranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_n: int = 15) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        pairs = []
        for c in candidates:
            text = c.get("text", "") or ""
            section_title = c.get("section_title", "") or ""
            section_path = c.get("section_path", "") or ""
            compound = f"Section: {section_title}\nPath: {section_path}\nText: {text}"
            pairs.append([query, compound])

        scores = self.model.predict(pairs)
        reranked = []
        for c, s in zip(candidates, scores):
            item = dict(c)
            item["score"] = float(s)
            reranked.append(item)

        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked[:top_n]


# ============================================================
# Context Builder
# ============================================================

def build_context(chunks: List[Dict[str, Any]]) -> str:
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(
            f"[{i}] "
            f"ID: {c.get('element_id', '')}\n"
            f"Section: {c.get('section_title', '')}\n"
            f"Path: {c.get('section_path', '')}\n"
            f"Page: {c.get('page', '')}\n"
            f"Type: {c.get('type', '')}\n"
            f"Source: {c.get('source', '')}\n"
            f"Score: {c.get('score', 0.0):.6f}\n"
            f"Text: {c.get('text', '')}\n"
        )
    return "\n" + ("\n" + "-" * 80 + "\n").join(lines)


# ============================================================
# Gemini
# ============================================================

class GeminiGenerator:
    def __init__(self, api_key: str, model_name: str):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    def generate(self, query: str, refined_query: str, context: str) -> str:
        prompt = f"""
You are a veterinary diagnostic support assistant.

User original query:
{query}

Refined query with follow-up answers:
{refined_query}

Retrieved evidence:
{context}

Instructions:
- Answer ONLY from the evidence.
- If evidence is incomplete, say so clearly.
- Do not make a definitive diagnosis unless strongly supported.
- Provide likely differentials.
- Mention red-flag/emergency possibilities if present.
- Ask for clinically useful next steps.
- Keep the answer structured and practical for a vet workflow.
"""
        resp = self.model.generate_content(prompt)
        return getattr(resp, "text", str(resp))


# ============================================================
# App init helpers
# ============================================================

@st.cache_resource(show_spinner=False)
def init_embedder(model_name: str) -> Embedder:
    return Embedder(model_name=model_name)


@st.cache_resource(show_spinner=False)
def init_bm25(pkl_path: str) -> LocalBM25Retriever:
    return LocalBM25Retriever(pkl_path=pkl_path)


@st.cache_resource(show_spinner=False)
def init_qdrant(url: str, api_key: Optional[str]) -> QdrantClient:
    if api_key:
        return QdrantClient(url=url, api_key=api_key)
    return QdrantClient(url=url)


@st.cache_resource(show_spinner=False)
def init_graph_driver(uri: str, username: str, password: str):
    return GraphDatabase.driver(uri, auth=(username, password))


@st.cache_resource(show_spinner=False)
def init_reranker(model_name: str) -> Reranker:
    return Reranker(model_name=model_name)


@st.cache_resource(show_spinner=False)
def init_gemini(api_key: str, model_name: str) -> GeminiGenerator:
    return GeminiGenerator(api_key=api_key, model_name=model_name)


# ============================================================
# Main app
# ============================================================

def main():
    st.set_page_config(page_title="Vet RAG Debug Assistant", layout="wide")
    st.title("Vet Doctor RAG - Full Debug Version")

    try:
        config = load_config()
    except Exception as e:
        st.error(f"Failed to load config: {e}")
        st.stop()

    # ---------------- Sidebar ----------------
    st.sidebar.header("Settings")

    debug_mode = st.sidebar.checkbox("Debug mode", value=True)

    bm25_top_k = st.sidebar.number_input("BM25 top-k", min_value=1, max_value=100, value=int(config.get("retrieval", {}).get("bm25_top_k", 15)))
    dense_top_k = st.sidebar.number_input("Dense top-k", min_value=1, max_value=100, value=int(config.get("retrieval", {}).get("dense_top_k", 15)))
    graph_top_k = st.sidebar.number_input("Graph top-k", min_value=1, max_value=100, value=int(config.get("retrieval", {}).get("graph_top_k", 20)))
    fused_top_k = st.sidebar.number_input("Fused top-k", min_value=1, max_value=200, value=int(config.get("retrieval", {}).get("fused_top_k", 40)))
    rerank_top_n = st.sidebar.number_input("Rerank top-n", min_value=1, max_value=100, value=int(config.get("retrieval", {}).get("rerank_top_n", 15)))
    rrf_k = st.sidebar.number_input("RRF k", min_value=1, max_value=200, value=int(config.get("retrieval", {}).get("rrf_k", 60)))

    # ---------------- Init components ----------------
    bm25_retriever = None
    dense_retriever = None
    graph_retriever = None
    reranker = None
    gemini = None

    init_errors = []

    # BM25
    try:
        bm25_pkl_path = config["bm25"]["pkl_path"]
        bm25_retriever = init_bm25(bm25_pkl_path)
        st.sidebar.success("BM25 loaded")
    except Exception as e:
        init_errors.append(f"BM25 init failed: {e}")

    # Embedder + dense
    try:
        embedder = init_embedder(config["embedding"]["model_name"])
        qdrant_client = init_qdrant(
            url=config["qdrant"]["url"],
            api_key=config["qdrant"].get("api_key")
        )
        dense_retriever = DenseRetriever(
            client=qdrant_client,
            collection_name=config["qdrant"]["collection_name"],
            embedder=embedder
        )
        st.sidebar.success("Dense retriever ready")
    except Exception as e:
        init_errors.append(f"Dense init failed: {e}")

    # Graph
    try:
        graph_driver = init_graph_driver(
            uri=config["graph"]["uri"],
            username=config["graph"]["username"],
            password=config["graph"]["password"]
        )
        graph_retriever = GraphRetriever(graph_driver)
        st.sidebar.success("Graph retriever ready")
    except Exception as e:
        init_errors.append(f"Graph init failed: {e}")

    # Reranker
    try:
        reranker = init_reranker(config["reranker"]["model_name"])
        st.sidebar.success("Reranker ready")
    except Exception as e:
        init_errors.append(f"Reranker init failed: {e}")

    # Gemini
    try:
        gemini = init_gemini(
            api_key=config["gemini"]["api_key"],
            model_name=config["gemini"]["model_name"]
        )
        st.sidebar.success("Gemini ready")
    except Exception as e:
        init_errors.append(f"Gemini init failed: {e}")

    if init_errors:
        with st.expander("Initialization warnings", expanded=True):
            for err in init_errors:
                st.warning(err)

    # ---------------- Session state ----------------
    if "stage" not in st.session_state:
        st.session_state.stage = "initial"

    if "original_query" not in st.session_state:
        st.session_state.original_query = ""

    if "bm25_results" not in st.session_state:
        st.session_state.bm25_results = []

    if "followup_questions" not in st.session_state:
        st.session_state.followup_questions = []

    if "followup_answers" not in st.session_state:
        st.session_state.followup_answers = {}

    if "refined_query" not in st.session_state:
        st.session_state.refined_query = ""

    if "dense_results" not in st.session_state:
        st.session_state.dense_results = []

    if "graph_results" not in st.session_state:
        st.session_state.graph_results = []

    if "fused_results" not in st.session_state:
        st.session_state.fused_results = []

    if "reranked_results" not in st.session_state:
        st.session_state.reranked_results = []

    if "graph_cypher" not in st.session_state:
        st.session_state.graph_cypher = ""

    if "final_answer" not in st.session_state:
        st.session_state.final_answer = ""

    # ---------------- Query input ----------------
    query = st.text_input("Enter veterinary query", value=st.session_state.original_query, placeholder="e.g. dog pale gums and weakness")

    col_a, col_b = st.columns([1, 1])

    with col_a:
        run_bm25_btn = st.button("Run first retrieval (BM25)")

    with col_b:
        reset_btn = st.button("Reset")

    if reset_btn:
        for key in [
            "stage", "original_query", "bm25_results", "followup_questions",
            "followup_answers", "refined_query", "dense_results", "graph_results",
            "fused_results", "reranked_results", "graph_cypher", "final_answer"
        ]:
            if key == "stage":
                st.session_state[key] = "initial"
            elif isinstance(st.session_state.get(key), list):
                st.session_state[key] = []
            elif isinstance(st.session_state.get(key), dict):
                st.session_state[key] = {}
            else:
                st.session_state[key] = ""
        st.rerun()

    # ---------------- Step 1: BM25 ----------------
    if run_bm25_btn:
        st.session_state.original_query = query
        st.session_state.final_answer = ""

        if not bm25_retriever:
            st.error("BM25 retriever not available.")
        else:
            try:
                bm25_results = bm25_retriever.retrieve(query, top_k=int(bm25_top_k))
                st.session_state.bm25_results = bm25_results

                ask_followups = needs_followup(query, bm25_results)
                if ask_followups:
                    st.session_state.followup_questions = generate_followup_questions(query)
                    st.session_state.stage = "followup"
                else:
                    st.session_state.followup_questions = []
                    st.session_state.stage = "second_retrieval"
            except Exception as e:
                st.error(f"BM25 retrieval failed: {e}")
                if debug_mode:
                    st.code(traceback.format_exc())

    # Show BM25 results
    if st.session_state.bm25_results:
        render_results_table(st.session_state.bm25_results, "BM25 Results", "bm25_table")

    # ---------------- Step 2: Follow-ups ----------------
    if st.session_state.stage == "followup" and st.session_state.followup_questions:
        st.markdown("### Follow-up questions before second retrieval")

        answers = {}
        for i, fq in enumerate(st.session_state.followup_questions):
            answers[fq] = st.text_input(fq, value=st.session_state.followup_answers.get(fq, ""), key=f"followup_{i}")

        if st.button("Run second retrieval"):
            st.session_state.followup_answers = answers
            st.session_state.refined_query = build_refined_query(st.session_state.original_query, answers)
            st.session_state.stage = "second_retrieval"
            st.rerun()

    elif st.session_state.stage == "second_retrieval" and not st.session_state.refined_query:
        st.session_state.refined_query = st.session_state.original_query

    # ---------------- Step 3: Dense + Graph + RRF + Rerank ----------------
    if st.session_state.stage == "second_retrieval":
        if st.button("Execute dense + graph + fusion + rerank"):
            refined_query = st.session_state.refined_query or st.session_state.original_query

            dense_results = []
            graph_results = []
            fused_results = []
            reranked_results = []

            # Dense
            try:
                if dense_retriever:
                    dense_results = dense_retriever.retrieve(refined_query, top_k=int(dense_top_k))
                st.session_state.dense_results = dense_results
            except Exception as e:
                st.error(f"Dense retrieval failed: {e}")
                if debug_mode:
                    st.code(traceback.format_exc())

            # Graph
            try:
                if graph_retriever:
                    seed_ids = [r["element_id"] for r in st.session_state.bm25_results[:10]]
                    if dense_results:
                        dense_seed_ids = [r["element_id"] for r in dense_results[:10]]
                        seed_ids = list(dict.fromkeys(seed_ids + dense_seed_ids))

                    graph_results, cypher = graph_retriever.retrieve_related(
                        candidate_ids=seed_ids,
                        top_k=int(graph_top_k)
                    )
                    st.session_state.graph_cypher = cypher
                    st.session_state.graph_results = graph_results
            except Exception as e:
                st.error(f"Graph retrieval failed: {e}")
                if debug_mode:
                    st.code(traceback.format_exc())

            # Fuse
            try:
                fused_results = reciprocal_rank_fusion(
                    [
                        st.session_state.bm25_results[:int(bm25_top_k)],
                        dense_results[:int(dense_top_k)],
                        graph_results[:int(graph_top_k)],
                    ],
                    k=int(rrf_k)
                )[:int(fused_top_k)]
                st.session_state.fused_results = fused_results
            except Exception as e:
                st.error(f"Fusion failed: {e}")
                if debug_mode:
                    st.code(traceback.format_exc())

            # Rerank
            try:
                if reranker:
                    reranked_results = reranker.rerank(
                        query=refined_query,
                        candidates=fused_results,
                        top_n=int(rerank_top_n)
                    )
                else:
                    reranked_results = fused_results[:int(rerank_top_n)]

                st.session_state.reranked_results = reranked_results
            except Exception as e:
                st.error(f"Reranking failed: {e}")
                if debug_mode:
                    st.code(traceback.format_exc())

            # Gemini
            try:
                if gemini and st.session_state.reranked_results:
                    context = build_context(st.session_state.reranked_results)
                    answer = gemini.generate(
                        query=st.session_state.original_query,
                        refined_query=refined_query,
                        context=context
                    )
                    st.session_state.final_answer = answer
            except Exception as e:
                st.error(f"Gemini generation failed: {e}")
                if debug_mode:
                    st.code(traceback.format_exc())

    # ---------------- Show refined query ----------------
    if st.session_state.refined_query:
        st.markdown("### Refined query used for second retrieval")
        st.code(st.session_state.refined_query)

    # ---------------- Dense results ----------------
    if st.session_state.dense_results:
        render_results_table(st.session_state.dense_results, "Dense Results", "dense_table")

    # ---------------- Graph results ----------------
    if st.session_state.graph_results:
        render_results_table(st.session_state.graph_results, "Graph Retrieval Results", "graph_table")

        with st.expander("Graph Cypher Query", expanded=False):
            st.code(st.session_state.graph_cypher, language="cypher")

    # ---------------- Fused results ----------------
    if st.session_state.fused_results:
        render_results_table(st.session_state.fused_results, "RRF Fused Results", "fused_table")

    # ---------------- Reranked results ----------------
    if st.session_state.reranked_results:
        render_results_table(st.session_state.reranked_results, "Reranked Results", "rerank_table")

    # ---------------- Final answer ----------------
    if st.session_state.final_answer:
        st.markdown("## Final Answer")
        st.write(st.session_state.final_answer)

    # ---------------- Raw debug JSON ----------------
    if debug_mode:
        with st.expander("Raw debug payloads", expanded=False):
            st.markdown("#### BM25")
            st.json(st.session_state.bm25_results)

            st.markdown("#### Follow-up Answers")
            st.json(st.session_state.followup_answers)

            st.markdown("#### Dense")
            st.json(st.session_state.dense_results)

            st.markdown("#### Graph")
            st.json(st.session_state.graph_results)

            st.markdown("#### Fused")
            st.json(st.session_state.fused_results)

            st.markdown("#### Reranked")
            st.json(st.session_state.reranked_results)


if __name__ == "__main__":
    main()