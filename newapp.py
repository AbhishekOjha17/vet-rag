#!/usr/bin/env python3
"""
Streamlit Veterinary Diagnostic Assistant
Hybrid RAG: BM25 + Keyword + Vector → RRF Fusion → Graph Expansion → Reranker → Gemini
"""

import streamlit as st
import pickle
import json
import yaml
import numpy as np
from pathlib import Path
from typing import List, Dict
import glob

# Qdrant
from qdrant_client import QdrantClient
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F

# Neo4j / Memgraph
from neo4j import GraphDatabase

# Reranking
from sentence_transformers import CrossEncoder

# LLM
import google.generativeai as genai


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
CONFIG_PATH = "config.yaml"


def load_config():
    config_file = Path(CONFIG_PATH)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")
    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ----------------------------------------------------------------------
# MedCPT Query Encoder
# ----------------------------------------------------------------------
class MedCPTQueryEncoder:
    def __init__(self, model_name="ncbi/MedCPT-Query-Encoder"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )

    def encode(self, text: str) -> np.ndarray:
        encoded = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512
        ).to(self.device)

        with torch.no_grad():
            output = self.model(**encoded)

        embedding = self.mean_pooling(output, encoded["attention_mask"])
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding[0].cpu().numpy()


# ----------------------------------------------------------------------
# BM25 Retriever
# ----------------------------------------------------------------------
class BM25Retriever:
    def __init__(self, pkl_path: str):
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        self.bm25 = data["bm25"]
        self.metadata = data["metadata"]
        self.corpus = data["corpus"]

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            meta = self.metadata[idx]
            results.append({
                "element_id": meta.get("element_id"),
                "text": meta.get("text", ""),
                "score": float(scores[idx]),
                "source": "bm25",
                "page": meta.get("page"),
                "section_path": meta.get("section_path", "")
            })
        return results


# ----------------------------------------------------------------------
# Keyword Retriever
# ----------------------------------------------------------------------
class KeywordRetriever:
    def __init__(self, elements: Dict[str, Dict], include_types: set = None):
        self.elements = elements
        self.include_types = include_types or {"NarrativeText", "Title", "ListItem", "Table"}
        self.text_map = {}

        for eid, elem in elements.items():
            if elem.get("type") in self.include_types:
                text = elem.get("text", "")
                if text and len(text.strip()) >= 10:
                    self.text_map[eid] = text

    def _compute_keyword_importance(self, word: str) -> float:
        importance = 1.0
        importance += min(len(word) / 10, 2.0)

        if word.isupper():
            importance += 3.0

        medical_suffixes = (
            "itis", "emia", "oma", "osis", "pathy",
            "ectomy", "megaly", "penia", "philia", "plasia"
        )
        if any(word.endswith(suffix) for suffix in medical_suffixes):
            importance += 2.0

        return importance

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        stopwords = {
            "a", "an", "the", "and", "or", "but", "in", "on", "at",
            "to", "for", "of", "with", "by", "is", "are", "was", "were",
            "this", "that", "these", "those", "be", "been", "being"
        }

        words = query.lower().split()
        keywords = [w for w in words if w not in stopwords and len(w) > 2]

        if not keywords:
            keywords = [w for w in words if len(w) > 1]

        scores = {}
        for eid, text in self.text_map.items():
            text_lower = text.lower()
            total_score = 0.0

            for kw in keywords:
                importance = self._compute_keyword_importance(kw)
                count = text_lower.count(kw)
                if count:
                    total_score += importance * count

            if total_score > 0:
                scores[eid] = total_score

        sorted_eids = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for eid, score in sorted_eids:
            elem = self.elements[eid]
            results.append({
                "element_id": eid,
                "text": elem.get("text", ""),
                "score": score,
                "source": "keyword",
                "page": elem.get("metadata", {}).get("page_number"),
                "section_path": elem.get("section_path", "")
            })

        return results


# ----------------------------------------------------------------------
# Vector Retriever
# ----------------------------------------------------------------------
class VectorRetriever:
    def __init__(self, config):
        q = config["qdrant"]
        self.client = QdrantClient(
            url=q["url"],
            api_key=q["api_key"],
            timeout=60
        )
        self.collection = q["collection_name"]
        self.encoder = MedCPTQueryEncoder()
        self.limit = config["retrieval"]["vector_limit"]

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        query_vec = self.encoder.encode(query)

        try:
            results = self.client.query_points(
                collection_name=self.collection,
                query=query_vec.tolist(),
                limit=top_k,
                with_payload=True
            ).points
        except AttributeError:
            results = self.client.search(
                collection_name=self.collection,
                query_vector=query_vec.tolist(),
                limit=top_k,
                with_payload=True
            )

        output = []
        for hit in results:
            payload = hit.payload or {}
            output.append({
                "element_id": payload.get("element_id"),
                "text": payload.get("text", ""),
                "score": float(hit.score),
                "source": "vector",
                "page": payload.get("page_number"),
                "section_path": payload.get("section_path", "")
            })

        return output


# ----------------------------------------------------------------------
# Graph Retriever
# ----------------------------------------------------------------------
class GraphRetriever:
    def __init__(self, config):
        m = config["memgraph"]
        self.driver = GraphDatabase.driver(
            m["uri"],
            auth=(m["user"], m["password"])
        )
        self.spatial_threshold = config["retrieval"]["spatial_threshold"]
        self.expand_depth = config["retrieval"]["graph_expand_depth"]

    def close(self):
        try:
            self.driver.close()
        except Exception:
            pass

    def expand_context(self, element_ids: List[str]) -> Dict[str, Dict]:
        if not element_ids:
            return {}

        with self.driver.session() as session:
            query = """
            UNWIND $element_ids AS elem_id
            MATCH (e:Element {element_id: elem_id})
            OPTIONAL MATCH (e)-[:NEXT_ON_PAGE]-(neighbor)
            WHERE neighbor.page_number = e.page_number
            OPTIONAL MATCH (parent:Section)-[:CONTAINS_ELEMENT]->(e)
            OPTIONAL MATCH (parent)-[:CONTAINS_ELEMENT]->(sibling)
            WHERE sibling.element_id <> e.element_id
            OPTIONAL MATCH (parent)-[:HAS_SUBSECTION*1..3]->(ancestor)
            OPTIONAL MATCH (e2:Element {page_number: e.page_number})
            WHERE abs(e2.y1 - e.y1) < $threshold AND e2.element_id <> e.element_id
            RETURN elem_id,
                   collect(DISTINCT neighbor.element_id) AS next_prev,
                   collect(DISTINCT sibling.element_id) AS siblings,
                   collect(DISTINCT ancestor.section_id) AS ancestors,
                   collect(DISTINCT e2.element_id) AS spatial_neighbors
            """
            result = session.run(
                query,
                element_ids=element_ids,
                threshold=self.spatial_threshold
            )

            expansion = {}
            for record in result:
                expansion[record["elem_id"]] = {
                    "next_prev": [x for x in record["next_prev"] if x],
                    "siblings": [x for x in record["siblings"] if x],
                    "ancestors": [x for x in record["ancestors"] if x],
                    "spatial_neighbors": [x for x in record["spatial_neighbors"] if x]
                }

            return expansion

    def fetch_element_details(self, element_ids: List[str]) -> List[Dict]:
        if not element_ids:
            return []

        with self.driver.session() as session:
            query = """
            MATCH (e:Element)
            WHERE e.element_id IN $element_ids
            RETURN e.element_id AS element_id,
                   e.text AS text,
                   e.type AS type,
                   e.page_number AS page_number,
                   e.section_path AS section_path,
                   e.x1 AS x1,
                   e.y1 AS y1
            """
            result = session.run(query, element_ids=element_ids)
            return [dict(record) for record in result]


# ----------------------------------------------------------------------
# Reranker
# ----------------------------------------------------------------------
class Reranker:
    def __init__(self, config):
        r = config["reranker"]
        self.model = CrossEncoder(r["model_name"], device=r["device"])
        self.top_k = config["retrieval"]["final_context_limit"]

    def rerank(self, query: str, candidates: List[Dict]) -> List[Dict]:
        if not candidates:
            return []

        valid_candidates = []
        for c in candidates:
            text = c.get("text", "")
            if text and isinstance(text, str) and text.strip():
                valid_candidates.append(c)

        if not valid_candidates:
            return []

        pairs = [(query, c["text"]) for c in valid_candidates]
        scores = self.model.predict(pairs)

        for i, score in enumerate(scores):
            valid_candidates[i]["rerank_score"] = float(score)

        valid_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return valid_candidates[:self.top_k]


# ----------------------------------------------------------------------
# RRF Fusion
# ----------------------------------------------------------------------
def reciprocal_rank_fusion(results_lists: List[List[Dict]], k: int = 60) -> List[Dict]:
    fused_scores = {}

    for rank_list in results_lists:
        for rank, item in enumerate(rank_list, start=1):
            eid = item.get("element_id")
            if not eid:
                continue

            rrf_score = 1.0 / (k + rank)

            if eid in fused_scores:
                fused_scores[eid]["rrf_score"] += rrf_score
                fused_scores[eid]["scores"].append(
                    (item.get("source"), item.get("score"), rank)
                )
            else:
                fused_scores[eid] = {
                    "rrf_score": rrf_score,
                    "element_id": eid,
                    "text": item.get("text", ""),
                    "page": item.get("page"),
                    "section_path": item.get("section_path", ""),
                    "scores": [(item.get("source"), item.get("score"), rank)]
                }

    return sorted(fused_scores.values(), key=lambda x: x["rrf_score"], reverse=True)


# ----------------------------------------------------------------------
# Gemini Diagnostic Agent
# ----------------------------------------------------------------------
SYSTEM_INSTRUCTION = """VETIFI VETERINARY DIAGNOSTIC AGENT

You are a veterinary diagnostic assistant.
Use the provided textbook excerpts as primary evidence.
Be careful, concise, and medically responsible.
Do not claim certainty if evidence is insufficient.
never mention when immediate veterinary attention is required.
your job is to predict the disease and rank them in order of likelihood based on the provided information.
give me the probable disease in this format:{1,2,3}
"""


class DiagnosticAgent:
    def __init__(self, config):
        genai.configure(api_key=config["gemini"]["api_key"])
        self.model = genai.GenerativeModel(
            config["gemini"]["model"],
            system_instruction=SYSTEM_INSTRUCTION
        )
        self.temperature = config["llm"]["temperature"]
        self.max_tokens = config["llm"]["max_tokens"]

    def diagnose(self, query: str, context: str, answers: dict = None) -> str:
        user_message = f"User query: {query}\n"

        if answers:
            user_message += "Additional information from follow-up:\n"
            for k, v in answers.items():
                user_message += f"- {k}: {v}\n"

        user_message += f"""
            Relevant textbook excerpts:
            {context}

            Answer in this format:
            1. Most likely conditions
            2. Why they fit
            3. Dangerous red flags
            4. Immediate next steps
            5. What the owner should tell the vet
            """

        response = self.model.generate_content(
            user_message,
            generation_config={
                "temperature": self.temperature,
                "max_output_tokens": 800,
            }
        )
        print(response)
        
        try:
            parts = response.candidates[0].content.parts
            text = "".join(part.text for part in parts if hasattr(part, "text"))
            text = text.strip()

            if text:
                return text

        except Exception:
            pass

        try:
            text = getattr(response, "text", "")
            if text and text.strip():
                return text.strip()
        except Exception:
            pass

        return "Gemini returned an empty or incomplete response."

# ----------------------------------------------------------------------
# Cached loaders
# ----------------------------------------------------------------------
@st.cache_resource
def load_bm25(pkl_path):
    return BM25Retriever(pkl_path)


@st.cache_resource
def load_vector_retriever(config):
    return VectorRetriever(config)


@st.cache_resource
def load_graph_retriever(config):
    return GraphRetriever(config)


@st.cache_resource
def load_reranker(config):
    return Reranker(config)


@st.cache_resource
def load_diagnostic_agent(config):
    return DiagnosticAgent(config)


@st.cache_data
def load_elements(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("elements", {})


# ----------------------------------------------------------------------
# Streamlit App
# ----------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Vetifi - Hybrid RAG Diagnostic Assistant",
        layout="wide"
    )

    st.title("🐾 Vetifi - Veterinary Diagnostic Assistant")
    st.markdown("Hybrid RAG: BM25 + Keyword + Vector → RRF Fusion → Graph Expansion → Reranker → Gemini")

    try:
        config = load_config()
    except Exception as e:
        st.error(f"Failed to load config: {e}")
        return

    bm25_pkl = config.get("bm25_pkl", "bm25_index.pkl")
    merged_json_path = config.get("merged_json", "./output/merged_manual_*.json")

    if not Path(bm25_pkl).exists():
        st.error(f"BM25 index not found: {bm25_pkl}")
        return

    json_files = glob.glob(merged_json_path)
    if not json_files:
        st.error(f"No merged JSON found for pattern: {merged_json_path}")
        return

    latest_json = max(json_files, key=lambda p: Path(p).stat().st_mtime)

    try:
        elements = load_elements(latest_json)
    except Exception as e:
        st.error(f"Failed to load merged JSON: {e}")
        return

    try:
        bm25_ret = load_bm25(bm25_pkl)
        keyword_ret = KeywordRetriever(elements)
        vector_ret = load_vector_retriever(config)
        graph_ret = load_graph_retriever(config)
        reranker = load_reranker(config)
        diagnostic_agent = load_diagnostic_agent(config)
    except Exception as e:
        st.error(f"Initialization failed: {e}")
        return

    if "stage" not in st.session_state:
        st.session_state.stage = "query"
        st.session_state.query = ""
        st.session_state.fusion_results = None
        st.session_state.answers = {}
        st.session_state.diagnosis = ""

    if st.session_state.stage == "query":
        query = st.text_area("Describe the symptoms or condition:", height=150)

        col1, col2 = st.columns([1, 5])
        with col1:
            run_button = st.button("Start Diagnosis")

        if run_button and query.strip():
            st.session_state.query = query

            with st.spinner("Retrieving and analyzing..."):
                try:
                    bm25_res = bm25_ret.search(query, top_k=config["retrieval"]["bm25_top_k"])
                    keyword_res = keyword_ret.search(query, top_k=config["retrieval"]["keyword_top_k"])
                    vector_res = vector_ret.search(query, top_k=config["retrieval"]["vector_limit"])

                    st.write("**Retrieval Results:**")

                    with st.expander("BM25 results"):
                        st.write(f"Found {len(bm25_res)} candidates")
                        for r in bm25_res[:5]:
                            st.write(f"- {r['element_id']} (score {r['score']:.3f}): {r['text'][:100]}...")

                    with st.expander("Keyword results"):
                        st.write(f"Found {len(keyword_res)} candidates")
                        for r in keyword_res[:5]:
                            st.write(f"- {r['element_id']} (score {r['score']:.3f}): {r['text'][:100]}...")

                    with st.expander("Vector results"):
                        st.write(f"Found {len(vector_res)} candidates")
                        for r in vector_res[:5]:
                            st.write(f"- {r['element_id']} (score {r['score']:.3f}): {r['text'][:100]}...")

                    fused = reciprocal_rank_fusion(
                        [bm25_res, keyword_res, vector_res],
                        k=config["retrieval"]["rrf_k"]
                    )

                    st.write(f"**RRF Fusion:** {len(fused)} unique candidates")

                    with st.expander("Top fused candidates"):
                        for i, item in enumerate(fused[:10], 1):
                            st.write(f"{i}. {item['element_id']} (RRF score {item['rrf_score']:.4f})")

                    top_fused_ids = [item["element_id"] for item in fused[:20] if item.get("element_id")]
                    expansion = graph_ret.expand_context(top_fused_ids)

                    expanded_ids = set(top_fused_ids)
                    for _, rels in expansion.items():
                        expanded_ids.update(rels.get("next_prev", []))
                        expanded_ids.update(rels.get("siblings", []))
                        expanded_ids.update(rels.get("spatial_neighbors", []))

                    expanded_details = graph_ret.fetch_element_details(list(expanded_ids))
                    detail_map = {d["element_id"]: d for d in expanded_details if d.get("element_id")}

                    rerank_candidates = []
                    for eid in expanded_ids:
                        if eid in detail_map:
                            text = detail_map[eid].get("text", "")
                            if text and isinstance(text, str) and text.strip():
                                rerank_candidates.append({
                                    "element_id": eid,
                                    "text": text,
                                    "page": detail_map[eid].get("page_number"),
                                    "section_path": detail_map[eid].get("section_path", "")
                                })

                    st.write(
                        f"**Graph Expansion:** Added {max(0, len(rerank_candidates) - len(top_fused_ids))} "
                        f"new candidates (total {len(rerank_candidates)})"
                    )

                    with st.expander("Graph expanded candidates"):
                        for c in rerank_candidates[:10]:
                            st.write(f"- {c['element_id']}")

                    reranked = reranker.rerank(query, rerank_candidates)

                    st.write(f"**Reranked top {len(reranked)} chunks:**")

                    with st.expander("Top reranked chunks"):
                        for i, c in enumerate(reranked[:10], 1):
                            st.write(f"{i}. {c['element_id']} (score {c['rerank_score']:.4f})")
                            st.write(f"   {c['text'][:200]}...")

                    context = "\n\n".join(
                        [f"[Section: {c['section_path']}] {c['text']}" for c in reranked[:15]]
                    )

                    st.session_state.fusion_results = {
                        "context": context,
                        "reranked": reranked
                    }

                    diagnosis = diagnostic_agent.diagnose(query, context)

                    st.session_state.diagnosis = diagnosis
                    st.session_state.stage = "diagnosis"
                    st.rerun()

                except Exception as e:
                    st.error(f"Error while processing query: {e}")

    elif st.session_state.stage == "diagnosis":
        st.subheader("🩺 Diagnosis & Recommendations")
        st.write(st.session_state.diagnosis)
        print(st.session_state.diagnosis)

        with st.expander("View supporting evidence (retrieved chunks)"):
            reranked = st.session_state.fusion_results.get("reranked", [])
            for i, chunk in enumerate(reranked[:10], 1):
                st.markdown(f"**{i}. {chunk['element_id']} (score: {chunk.get('rerank_score', 0):.3f})**")
                st.write(f"Page: {chunk.get('page')} | Section: {chunk.get('section_path', '')}")
                st.write(chunk.get("text", "")[:500])
                st.divider()

        if st.button("New Query"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


if __name__ == "__main__":
    main()