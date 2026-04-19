#!/usr/bin/env python3
"""
Streamlit Veterinary Diagnostic Assistant
Improved Hybrid RAG Pipeline with Full Transparency and Follow-up
"""

import re
import ast
import json
import glob
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple

import yaml
import numpy as np
import streamlit as st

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

from app import CONFIG_PATH

# Optional stemmer
try:
    from nltk.stem import PorterStemmer
    STEMMER = PorterStemmer()
except Exception:
    STEMMER = None


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
def normalize_memgraph_uri(uri: str) -> str:
    if not uri:
        return "bolt://localhost:7687"

    uri = str(uri).strip()
    if uri.startswith("bolt://memgraph"):
        uri = uri.replace("bolt://memgraph", "bolt://localhost", 1)
    elif uri.startswith("neo4j://memgraph"):
        uri = uri.replace("neo4j://memgraph", "bolt://localhost", 1)

    uri = re.sub(r"/[^/]+$", "", uri)
    if uri in {"bolt://localhost", "neo4j://localhost"}:
        uri = "bolt://localhost:7687"
    return uri


def get_memgraph_auth(memgraph_cfg: Dict[str, Any]):
    user = str(memgraph_cfg.get("user", "") or "").strip()
    password = str(memgraph_cfg.get("password", "") or "").strip()
    if user:
        return (user, password)
    return None


def load_config() -> Dict[str, Any]:
    # Never touch st.secrets before we know it exists safely
    config_path = "config.yaml"

    try:
        if hasattr(st, "secrets") and len(st.secrets) > 0:
            config_path = st.secrets.get("app", {}).get("config_path", "config.yaml")
    except Exception:
        config_path = "config.yaml"

    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    except Exception as e:
        raise RuntimeError(f"Failed to read YAML config: {e}")

    if not isinstance(config, dict):
        raise ValueError("Config file is invalid. Expected a dictionary at root level.")

    config.setdefault("qdrant", {})
    config.setdefault("memgraph", {})
    config.setdefault("gemini", {})
    config.setdefault("reranker", {})
    config.setdefault("retrieval", {})
    config.setdefault("followup", {})
    config.setdefault("llm", {})
    config.setdefault("bm25", {})
    config.setdefault("embedding", {})

    # Local Memgraph defaults
    config["memgraph"].setdefault("uri", "bolt://localhost:7687")
    config["memgraph"].setdefault("user", "")
    config["memgraph"].setdefault("password", "")
    config["memgraph"].setdefault("ssl", False)

    # Optional Streamlit secrets override
    try:
        if hasattr(st, "secrets") and len(st.secrets) > 0:
            if "qdrant" in st.secrets:
                if "api_key" in st.secrets["qdrant"]:
                    config["qdrant"]["api_key"] = st.secrets["qdrant"]["api_key"]
                if "url" in st.secrets["qdrant"]:
                    config["qdrant"]["url"] = st.secrets["qdrant"]["url"]
                if "collection_name" in st.secrets["qdrant"]:
                    config["qdrant"]["collection_name"] = st.secrets["qdrant"]["collection_name"]
                if "vector_size" in st.secrets["qdrant"]:
                    config["qdrant"]["vector_size"] = st.secrets["qdrant"]["vector_size"]

            if "memgraph" in st.secrets:
                if "uri" in st.secrets["memgraph"]:
                    config["memgraph"]["uri"] = st.secrets["memgraph"]["uri"]
                if "user" in st.secrets["memgraph"]:
                    config["memgraph"]["user"] = st.secrets["memgraph"]["user"]
                if "password" in st.secrets["memgraph"]:
                    config["memgraph"]["password"] = st.secrets["memgraph"]["password"]

            if "gemini" in st.secrets:
                if "api_key" in st.secrets["gemini"]:
                    config["gemini"]["api_key"] = st.secrets["gemini"]["api_key"]
                if "old_api_key" in st.secrets["gemini"]:
                    config["gemini"]["old_api_key"] = st.secrets["gemini"]["old_api_key"]
                if "model" in st.secrets["gemini"]:
                    config["gemini"]["model"] = st.secrets["gemini"]["model"]

            if "reranker" in st.secrets:
                if "model_name" in st.secrets["reranker"]:
                    config["reranker"]["model_name"] = st.secrets["reranker"]["model_name"]
                if "device" in st.secrets["reranker"]:
                    config["reranker"]["device"] = st.secrets["reranker"]["device"]

            if "retrieval" in st.secrets:
                for key, value in st.secrets["retrieval"].items():
                    config["retrieval"][key] = value

            if "followup" in st.secrets:
                for key, value in st.secrets["followup"].items():
                    config["followup"][key] = value

            if "llm" in st.secrets:
                for key, value in st.secrets["llm"].items():
                    config["llm"][key] = value

            if "bm25" in st.secrets:
                for key, value in st.secrets["bm25"].items():
                    config["bm25"][key] = value

            if "embedding" in st.secrets:
                for key, value in st.secrets["embedding"].items():
                    config["embedding"][key] = value

            if "app" in st.secrets:
                for key, value in st.secrets["app"].items():
                    config[key] = value
    except Exception:
        pass

    config["memgraph"]["uri"] = normalize_memgraph_uri(config.get("memgraph", {}).get("uri", ""))
    config["memgraph"]["user"] = str(config.get("memgraph", {}).get("user", "") or "")
    config["memgraph"]["password"] = str(config.get("memgraph", {}).get("password", "") or "")

    if "bm25_pkl" not in config:
        config["bm25_pkl"] = config.get("bm25", {}).get("pkl_path", "bm25_index.pkl")

    if "merged_json" not in config:
        config["merged_json"] = config.get("merged_json", "./output/merged_manual_*.json")

    config["reranker"].setdefault("model_name", "ncbi/MedCPT-Cross-Encoder")
    config["reranker"].setdefault("device", "cuda" if torch.cuda.is_available() else "cpu")

    required_fields = [
        ("qdrant", "url"),
        ("qdrant", "api_key"),
        ("qdrant", "collection_name"),
        ("memgraph", "uri"),
        ("gemini", "api_key"),
        ("gemini", "model"),
        ("reranker", "model_name"),
    ]

    missing = []
    for section, key in required_fields:
        if not config.get(section, {}).get(key):
            missing.append(f"{section}.{key}")

    if missing:
        raise ValueError("Missing required config values: " + ", ".join(missing))

    return config


# ----------------------------------------------------------------------
# Chunk Quality Filters
# ----------------------------------------------------------------------
MIN_MEANINGFUL_CHARS = 40


def is_header_like(text: str) -> bool:
    if not text:
        return True

    cleaned = " ".join(text.strip().split())
    if len(cleaned) < MIN_MEANINGFUL_CHARS:
        return True

    if "\n" not in cleaned and cleaned.count(".") == 0 and cleaned.count(":") <= 1:
        words = cleaned.split()
        if len(words) <= 8:
            title_case_ratio = sum(1 for w in words if w[:1].isupper()) / max(len(words), 1)
            if title_case_ratio >= 0.6:
                return True
    return False


def is_meaningful_chunk(text: str, min_chars: int = MIN_MEANINGFUL_CHARS) -> bool:
    if not isinstance(text, str):
        return False

    cleaned = " ".join(text.strip().split())
    if len(cleaned) < min_chars:
        return False
    if len(simple_tokenize(cleaned)) < 6:
        return False
    if is_header_like(cleaned):
        return False
    return True


# ----------------------------------------------------------------------
# Text Normalization
# ----------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else",
    "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "their", "there",
    "has", "have", "had", "do", "does", "did",
    "as", "into", "over", "under", "up", "down", "out", "about",
    "my", "your", "his", "her", "our", "owner", "pet", "animal"
}


def simple_tokenize(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r"[a-zA-Z][a-zA-Z0-9\-]+", text.lower())


def normalize_token(token: str) -> str:
    token = token.lower().strip()
    if STEMMER is not None:
        return STEMMER.stem(token)
    return token


def normalize_tokens(tokens: List[str]) -> List[str]:
    return [normalize_token(t) for t in tokens if t and t not in STOPWORDS]


def normalize_text_to_tokens(text: str) -> List[str]:
    return normalize_tokens(simple_tokenize(text))


def deduplicate_by_key(items: List[Dict], key: str) -> List[Dict]:
    seen = set()
    output = []
    for item in items:
        value = item.get(key)
        if value and value not in seen:
            seen.add(value)
            output.append(item)
    return output


# ----------------------------------------------------------------------
# Query Expansion
# ----------------------------------------------------------------------
class VeterinaryQueryExpander:
    def __init__(self):
        self.species_map = {
            "dog": ["canine", "puppy", "dogs"],
            "cat": ["feline", "kitten", "cats"],
            "cow": ["bovine", "cattle", "calf"],
            "horse": ["equine", "foal"],
            "goat": ["caprine"],
            "sheep": ["ovine", "lamb"],
        }

        self.symptom_synonyms = {
            "vomiting": ["vomit", "vomited", "emesis", "retching", "regurgitation"],
            "vomit": ["vomiting", "emesis", "regurgitation"],
            "diarrhea": ["diarrhoea", "loose stool", "watery stool", "watery feces", "loose feces"],
            "diarrhoea": ["diarrhea", "loose stool", "watery stool", "watery feces"],
            "lethargy": ["weakness", "depressed", "fatigue", "listless"],
            "weakness": ["lethargy", "fatigue", "collapse"],
            "fever": ["pyrexia", "high temperature"],
            "cough": ["coughing", "retch", "respiratory"],
            "seizure": ["convulsion", "fits", "neurologic episode"],
            "itching": ["pruritus", "scratch", "scratching"],
            "pale": ["pallor", "anemia", "anaemia"],
            "bloody": ["blood", "hemorrhagic", "haemorrhagic"],
            "dehydration": ["dehydrated", "fluid loss"],
            "pain": ["painful", "tenderness", "discomfort"],
            "abdomen": ["abdominal", "belly", "stomach"],
            "breathing": ["dyspnea", "dyspnoea", "respiratory distress"],
            "urination": ["urine", "dysuria", "stranguria"],
        }

    def extract_species(self, query: str) -> Optional[str]:
        q = query.lower()
        for species, aliases in self.species_map.items():
            if species in q:
                return species
            for alias in aliases:
                if alias in q:
                    return species
        return None

    def expand(self, query: str) -> Dict[str, Any]:
        raw_tokens = simple_tokenize(query)
        norm_tokens = normalize_tokens(raw_tokens)

        expanded_terms = set(norm_tokens)
        detected_species = self.extract_species(query)

        for token in raw_tokens:
            token_lower = token.lower()
            if token_lower in self.species_map:
                for alias in self.species_map[token_lower]:
                    expanded_terms.add(normalize_token(alias))

            if token_lower in self.symptom_synonyms:
                for syn in self.symptom_synonyms[token_lower]:
                    for syn_tok in simple_tokenize(syn):
                        expanded_terms.add(normalize_token(syn_tok))

        # lightweight phrase hints
        if "throwing up" in query.lower():
            for syn in ["vomiting", "vomit", "emesis", "regurgitation"]:
                expanded_terms.add(normalize_token(syn))

        if "loose stool" in query.lower() or "watery stool" in query.lower():
            for syn in ["diarrhea", "diarrhoea"]:
                expanded_terms.add(normalize_token(syn))

        return {
            "original_query": query,
            "raw_tokens": raw_tokens,
            "normalized_tokens": norm_tokens,
            "expanded_terms": sorted(expanded_terms),
            "species": detected_species,
        }


# ----------------------------------------------------------------------
# MedCPT Query Encoder
# ----------------------------------------------------------------------
class MedCPTQueryEncoder:
    def __init__(self, model_name: str = "ncbi/MedCPT-Query-Encoder"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * input_mask_expanded, 1)
        counts = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return summed / counts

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

        self.index_is_normalized = data.get("index_is_normalized", False)

    def search(self, query: str, expanded_terms: Optional[List[str]] = None, top_k: int = 10) -> List[Dict]:
        if expanded_terms:
            query_tokens = expanded_terms
        else:
            query_tokens = normalize_text_to_tokens(query)

        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            meta = self.metadata[idx]
            score = float(scores[idx])
            if score <= 0:
                continue

            results.append({
                "element_id": meta.get("element_id"),
                "text": meta.get("text", ""),
                "score": score,
                "source": "bm25",
                "page": meta.get("page"),
                "section_path": meta.get("section_path", "")
            })
        return results


# ----------------------------------------------------------------------
# Keyword Retriever
# ----------------------------------------------------------------------
class KeywordRetriever:
    def __init__(self, elements: Dict[str, Dict], include_types: Optional[Set[str]] = None):
        self.elements = elements
        self.include_types = include_types or {"NarrativeText", "Title", "ListItem", "Table"}
        self.text_map = {}
        self.doc_freq = {}
        self.total_docs = 0

        for eid, elem in elements.items():
            if elem.get("type") not in self.include_types:
                continue

            text = elem.get("text", "")
            if not is_meaningful_chunk(text):
                continue

            toks = set(normalize_text_to_tokens(text))
            if not toks:
                continue

            self.text_map[eid] = {
                "text": text,
                "tokens": toks,
                "metadata": elem.get("metadata", {}),
                "section_path": elem.get("section_path", "")
            }
            self.total_docs += 1

            for tok in toks:
                self.doc_freq[tok] = self.doc_freq.get(tok, 0) + 1

    def _idf(self, token: str) -> float:
        df = self.doc_freq.get(token, 0)
        return np.log((1 + self.total_docs) / (1 + df)) + 1.0

    def search(self, query: str, expanded_terms: Optional[List[str]] = None, top_k: int = 10) -> List[Dict]:
        query_terms = expanded_terms if expanded_terms else normalize_text_to_tokens(query)
        query_terms = [t for t in query_terms if len(t) > 1]

        scores = []
        for eid, item in self.text_map.items():
            text_tokens = item["tokens"]

            overlap_score = 0.0
            hit_count = 0
            for term in query_terms:
                if term in text_tokens:
                    overlap_score += self._idf(term)
                    hit_count += 1

            if hit_count > 0:
                coverage_bonus = hit_count / max(len(set(query_terms)), 1)
                final_score = overlap_score + (2.0 * coverage_bonus)
                scores.append((eid, final_score))

        scores.sort(key=lambda x: x[1], reverse=True)
        scores = scores[:top_k]

        results = []
        for eid, score in scores:
            item = self.text_map[eid]
            results.append({
                "element_id": eid,
                "text": item["text"],
                "score": float(score),
                "source": "keyword",
                "page": item["metadata"].get("page_number"),
                "section_path": item.get("section_path", "")
            })

        return results


# ----------------------------------------------------------------------
# Vector Retriever
# ----------------------------------------------------------------------
class VectorRetriever:
    def __init__(self, config: Dict[str, Any]):
        q = config["qdrant"]
        self.client = QdrantClient(
            url=q["url"],
            api_key=q["api_key"],
            timeout=60
        )
        self.collection = q["collection_name"]
        self.encoder = MedCPTQueryEncoder()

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
# Graph Retriever (enhanced with definition elements)
# ----------------------------------------------------------------------
class GraphRetriever:
    def __init__(self, config: Dict[str, Any]):
        m = config["memgraph"]
        driver_kwargs = {}
        auth = get_memgraph_auth(m)
        if auth is not None:
            driver_kwargs["auth"] = auth

        self.driver = GraphDatabase.driver(
            normalize_memgraph_uri(m["uri"]),
            **driver_kwargs
        )
        self.spatial_threshold = config["retrieval"].get("spatial_threshold", 80)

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

            OPTIONAL MATCH (e2:Element {page_number: e.page_number})
            WHERE abs(e2.y1 - e.y1) < $threshold AND e2.element_id <> e.element_id

            // Get definition elements under the same parent heading (one level up)
            OPTIONAL MATCH (parent)-[:HAS_SUBSECTION*0..1]->(top:Section)
            WHERE top.section_type IN ['heading', 'document']
            OPTIONAL MATCH (top)-[:HAS_SUBSECTION]->(def_section:Section {section_type: 'definition'})
            OPTIONAL MATCH (def_section)-[:CONTAINS_ELEMENT]->(def_elem)

            RETURN elem_id,
                   collect(DISTINCT neighbor.element_id) AS next_prev,
                   collect(DISTINCT sibling.element_id) AS siblings,
                   collect(DISTINCT e2.element_id) AS spatial_neighbors,
                   collect(DISTINCT def_elem.element_id) AS definition_elements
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
                    "spatial_neighbors": [x for x in record["spatial_neighbors"] if x],
                    "definition_elements": [x for x in record["definition_elements"] if x],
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
    def __init__(self, config: Dict[str, Any]):
        r = config["reranker"]
        self.model = CrossEncoder(r["model_name"], device=r["device"])
        self.top_k = config["retrieval"].get("final_context_limit", 12)
        self.post_graph_top_k = config["retrieval"].get("post_graph_rerank_top_k", max(self.top_k * 2, 16))

    def rerank(self, query: str, candidates: List[Dict], top_k: Optional[int] = None) -> List[Dict]:
        if not candidates:
            return []

        valid_candidates = []
        for c in candidates:
            text = c.get("text", "")
            if is_meaningful_chunk(text):
                valid_candidates.append(c)

        if not valid_candidates:
            return []

        pairs = [(query, c["text"]) for c in valid_candidates]
        scores = self.model.predict(pairs)

        for i, score in enumerate(scores):
            valid_candidates[i]["rerank_score"] = float(score)

        valid_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return valid_candidates[:(top_k or self.top_k)]

    def rerank_post_graph(self, query: str, candidates: List[Dict], top_k: Optional[int] = None) -> List[Dict]:
        return self.rerank(query=query, candidates=candidates, top_k=(top_k or self.post_graph_top_k))


# ----------------------------------------------------------------------
# Weighted RRF Fusion
# ----------------------------------------------------------------------
def reciprocal_rank_fusion(results_lists: List[List[Dict]], k: int = 60, source_weights: Optional[Dict[str, float]] = None) -> List[Dict]:
    source_weights = source_weights or {"bm25": 1.0, "keyword": 0.8, "vector": 1.2}
    fused_scores = {}

    for rank_list in results_lists:
        for rank, item in enumerate(rank_list, start=1):
            eid = item.get("element_id")
            if not eid:
                continue

            source = item.get("source", "unknown")
            weight = source_weights.get(source, 1.0)
            rrf_score = weight * (1.0 / (k + rank))

            if eid in fused_scores:
                fused_scores[eid]["rrf_score"] += rrf_score
                fused_scores[eid]["scores"].append((source, item.get("score"), rank))
            else:
                fused_scores[eid] = {
                    "rrf_score": rrf_score,
                    "element_id": eid,
                    "text": item.get("text", ""),
                    "page": item.get("page"),
                    "section_path": item.get("section_path", ""),
                    "scores": [(source, item.get("score"), rank)]
                }

    fused = list(fused_scores.values())
    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused


# ----------------------------------------------------------------------
# Gemini Diagnostic Agent
# ----------------------------------------------------------------------
ROUND1_SYSTEM_INSTRUCTION = """
You are a veterinary diagnostic reasoning assistant.

Your job in ROUND 1:
- Read the user symptoms and retrieved textbook evidence.
- Predict the top likely diseases/conditions.
- Return ONLY a Python-style list of dictionaries.
- Each dictionary must have keys:
  - disease
  - likelihood
  - why

Allowed likelihood values:
"high", "medium", "low"

Example output:
[
  {"disease": "Canine Parvoviral Enteritis", "likelihood": "high", "why": "bloody diarrhea, vomiting, lethargy"},
  {"disease": "Acute Pancreatitis", "likelihood": "medium", "why": "vomiting and abdominal pain"},
  {"disease": "Hemorrhagic Gastroenteritis", "likelihood": "medium", "why": "acute vomiting with bloody diarrhea"}
]

Do not add markdown.
Do not add explanation outside the list.
"""

ROUND2_SYSTEM_INSTRUCTION = """
You are a veterinary diagnostic assistant.

Use the provided textbook excerpts as primary evidence.
Be careful, concise, and medically responsible.
Do not claim certainty when evidence is limited.

Give the final answer in this exact structure:

1. Most likely conditions
2. Why they fit
3. Dangerous red flags
4. Immediate next steps
5. do citations from the chunks (properly, if taken infernce)
Be evidence-grounded.
"""


class DiagnosticAgent:
    def __init__(self, config: Dict[str, Any]):
        genai.configure(api_key=config["gemini"]["api_key"])
        self.model_round1 = genai.GenerativeModel(
            config["gemini"]["model"],
            system_instruction=ROUND1_SYSTEM_INSTRUCTION
        )
        self.model_round2 = genai.GenerativeModel(
            config["gemini"]["model"],
            system_instruction=ROUND2_SYSTEM_INSTRUCTION
        )
        self.temperature = config["llm"].get("temperature", 0.2)
        self.max_tokens = config["llm"].get("max_tokens", 1000)

    def _extract_text(self, response) -> str:
        try:
            parts = response.candidates[0].content.parts
            text = "".join(part.text for part in parts if hasattr(part, "text"))
            if text and text.strip():
                return text.strip()
        except Exception:
            pass

        try:
            text = getattr(response, "text", "")
            if text and text.strip():
                return text.strip()
        except Exception:
            pass

        return ""

    def predict_diseases(self, query: str, context: str) -> List[Dict[str, str]]:
        prompt = f"""
User query:
{query}

Relevant textbook excerpts:
{context}
"""

        response = self.model_round1.generate_content(
            prompt,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 400,
            }
        )

        text = self._extract_text(response)
        if not text:
            return []

        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                cleaned = []
                for item in parsed:
                    if isinstance(item, dict) and item.get("disease"):
                        cleaned.append({
                            "disease": str(item.get("disease")).strip(),
                            "likelihood": str(item.get("likelihood", "medium")).strip().lower(),
                            "why": str(item.get("why", "")).strip()
                        })
                return cleaned[:3]
        except Exception:
            pass

        # fallback regex
        diseases = []
        for line in text.splitlines():
            m = re.search(r'"?disease"?\s*:\s*"([^"]+)"', line, re.IGNORECASE)
            if m:
                diseases.append({
                    "disease": m.group(1).strip(),
                    "likelihood": "medium",
                    "why": ""
                })

        return diseases[:3]

    def diagnose(self, query: str, context: str, disease_hypotheses: Optional[List[Dict[str, str]]] = None) -> str:
        disease_block = ""
        if disease_hypotheses:
            disease_block = "\nPreliminary disease hypotheses:\n"
            for d in disease_hypotheses:
                disease_block += f"- {d['disease']} ({d.get('likelihood', 'medium')}): {d.get('why', '')}\n"

        prompt = f"""
User query:
{query}
{disease_block}

Relevant textbook excerpts:
{context}
"""

        response = self.model_round2.generate_content(
            prompt,
            generation_config={
                "temperature": self.temperature,
                "max_output_tokens": self.max_tokens,
            }
        )

        text = self._extract_text(response)
        if text:
            return text

        return "Gemini returned an empty or incomplete response."


# ----------------------------------------------------------------------
# Retrieval Orchestrator
# ----------------------------------------------------------------------
class RetrievalPipeline:
    def __init__(
        self,
        config: Dict[str, Any],
        bm25_ret: BM25Retriever,
        keyword_ret: KeywordRetriever,
        vector_ret: VectorRetriever,
        graph_ret: GraphRetriever,
        reranker: Reranker
    ):
        self.config = config
        self.bm25_ret = bm25_ret
        self.keyword_ret = keyword_ret
        self.vector_ret = vector_ret
        self.graph_ret = graph_ret
        self.reranker = reranker

    def _prepare_rerank_candidates(self, fused: List[Dict], detail_map: Dict[str, Dict], expanded_ids: Set[str]) -> List[Dict]:
        rerank_candidates = []
        for eid in expanded_ids:
            if eid in detail_map:
                text = detail_map[eid].get("text", "")
                if is_meaningful_chunk(text):
                    rerank_candidates.append({
                        "element_id": eid,
                        "text": text,
                        "page": detail_map[eid].get("page_number"),
                        "section_path": detail_map[eid].get("section_path", "")
                    })

        for item in fused[:self.config["retrieval"].get("fused_keep_top_n", 12)]:
            if is_meaningful_chunk(item.get("text", "")):
                rerank_candidates.append({
                    "element_id": item.get("element_id"),
                    "text": item.get("text", ""),
                    "page": item.get("page"),
                    "section_path": item.get("section_path", "")
                })

        return deduplicate_by_key(rerank_candidates, "element_id")

    def _build_context(self, reranked: List[Dict]) -> str:
        meaningful = [c for c in reranked if is_meaningful_chunk(c.get("text", ""))]
        return "\n\n".join(
            f"[Section: {c.get('section_path', '')} | Page: {c.get('page')}] {c.get('text', '')}"
            for c in meaningful
        )

    def run_retrieval_round(
        self,
        query: str,
        expanded_terms: Optional[List[str]] = None,
        vector_query: Optional[str] = None,
        debug_label: str = "Round"
    ) -> Dict[str, Any]:
        retrieval_cfg = self.config["retrieval"]

        bm25_res = self.bm25_ret.search(
            query=query,
            expanded_terms=expanded_terms,
            top_k=retrieval_cfg.get("bm25_top_k", 10)
        )

        keyword_res = self.keyword_ret.search(
            query=query,
            expanded_terms=expanded_terms,
            top_k=retrieval_cfg.get("keyword_top_k", 10)
        )

        vector_res = self.vector_ret.search(
            query=vector_query or query,
            top_k=retrieval_cfg.get("vector_limit", 10)
        )

        fused = reciprocal_rank_fusion(
            [bm25_res, keyword_res, vector_res],
            k=retrieval_cfg.get("rrf_k", 60),
            source_weights=retrieval_cfg.get(
                "source_weights",
                {"bm25": 1.0, "keyword": 0.8, "vector": 1.2}
            )
        )

        fused = deduplicate_by_key(fused, "element_id")
        top_for_graph = fused[:retrieval_cfg.get("graph_expand_top_n", 5)]

        top_ids = [item["element_id"] for item in top_for_graph if item.get("element_id")]
        expansion = self.graph_ret.expand_context(top_ids)

        expanded_ids = set(top_ids)
        for _, rels in expansion.items():
            expanded_ids.update(rels.get("next_prev", []))
            expanded_ids.update(rels.get("siblings", []))
            expanded_ids.update(rels.get("spatial_neighbors", []))
            expanded_ids.update(rels.get("definition_elements", []))

        expanded_details = self.graph_ret.fetch_element_details(list(expanded_ids))
        detail_map = {d["element_id"]: d for d in expanded_details if d.get("element_id")}

        rerank_candidates = self._prepare_rerank_candidates(fused, detail_map, expanded_ids)

        post_graph_reranked = self.reranker.rerank_post_graph(
            query=query,
            candidates=rerank_candidates,
            top_k=retrieval_cfg.get("post_graph_rerank_top_k", max(retrieval_cfg.get("final_context_limit", 12) * 2, 16))
        )

        reranked = self.reranker.rerank(
            query=query,
            candidates=post_graph_reranked,
            top_k=retrieval_cfg.get("final_context_limit", 12)
        )

        context = self._build_context(reranked)

        return {
            "bm25": bm25_res,
            "keyword": keyword_res,
            "vector": vector_res,
            "fused": fused,
            "graph_expansion": expansion,
            "expanded_details": detail_map,  # store all expanded elements details
            "rerank_candidates": rerank_candidates,
            "post_graph_reranked": post_graph_reranked,
            "reranked": reranked,
            "context": context,
            "label": debug_label,
        }

    def run_disease_round(
        self,
        original_query: str,
        species: Optional[str],
        diseases: List[Dict[str, str]],
        follow_up_text: str = ""  # additional user input
    ) -> Dict[str, Any]:
        # Append follow-up to query if provided
        enhanced_query = original_query
        if follow_up_text:
            enhanced_query = f"{original_query}\nAdditional information: {follow_up_text}"

        disease_queries = []
        for d in diseases[:3]:
            disease = d.get("disease", "").strip()
            if not disease:
                continue

            prefix = f"{species} " if species else ""
            disease_queries.extend([
                f"{prefix}{disease} diagnosis clinical signs",
                f"{prefix}{disease} treatment prognosis",
                f"{prefix}{disease} differential diagnosis",
            ])

        all_bm25, all_keyword, all_vector = [], [], []

        bm25_top = self.config["retrieval"].get("disease_round_bm25_top_k", 6)
        kw_top = self.config["retrieval"].get("disease_round_keyword_top_k", 6)
        vec_top = self.config["retrieval"].get("disease_round_vector_top_k", 6)

        for dq in disease_queries:
            expanded_terms = normalize_text_to_tokens(dq)

            all_bm25.extend(self.bm25_ret.search(dq, expanded_terms=expanded_terms, top_k=bm25_top))
            all_keyword.extend(self.keyword_ret.search(dq, expanded_terms=expanded_terms, top_k=kw_top))
            all_vector.extend(self.vector_ret.search(dq, top_k=vec_top))

        all_bm25 = deduplicate_by_key(all_bm25, "element_id")
        all_keyword = deduplicate_by_key(all_keyword, "element_id")
        all_vector = deduplicate_by_key(all_vector, "element_id")

        fused = reciprocal_rank_fusion(
            [all_bm25, all_keyword, all_vector],
            k=self.config["retrieval"].get("rrf_k", 60),
            source_weights=self.config["retrieval"].get(
                "source_weights",
                {"bm25": 1.0, "keyword": 0.8, "vector": 1.2}
            )
        )

        fused = deduplicate_by_key(fused, "element_id")
        top_ids = [
            item["element_id"]
            for item in fused[:self.config["retrieval"].get("graph_expand_top_n", 5)]
            if item.get("element_id")
        ]

        expansion = self.graph_ret.expand_context(top_ids)

        expanded_ids = set(top_ids)
        for _, rels in expansion.items():
            expanded_ids.update(rels.get("next_prev", []))
            expanded_ids.update(rels.get("siblings", []))
            expanded_ids.update(rels.get("spatial_neighbors", []))
            expanded_ids.update(rels.get("definition_elements", []))

        expanded_details = self.graph_ret.fetch_element_details(list(expanded_ids))
        detail_map = {d["element_id"]: d for d in expanded_details if d.get("element_id")}

        rerank_candidates = self._prepare_rerank_candidates(fused, detail_map, expanded_ids)

        combined_query = enhanced_query + " " + " ".join(d["disease"] for d in diseases if d.get("disease"))
        post_graph_reranked = self.reranker.rerank_post_graph(
            query=combined_query,
            candidates=rerank_candidates,
            top_k=self.config["retrieval"].get("post_graph_rerank_top_k", max(self.config["retrieval"].get("final_context_limit", 12) * 2, 16))
        )
        reranked = self.reranker.rerank(
            query=combined_query,
            candidates=post_graph_reranked,
            top_k=self.config["retrieval"].get("final_context_limit", 12)
        )

        context = self._build_context(reranked)

        return {
            "disease_queries": disease_queries,
            "bm25": all_bm25,
            "keyword": all_keyword,
            "vector": all_vector,
            "fused": fused,
            "graph_expansion": expansion,
            "expanded_details": detail_map,
            "rerank_candidates": rerank_candidates,
            "post_graph_reranked": post_graph_reranked,
            "reranked": reranked,
            "context": context,
            "label": "Round 2 Disease Retrieval",
        }


# ----------------------------------------------------------------------
# Cached loaders
# ----------------------------------------------------------------------
@st.cache_resource
def load_bm25(pkl_path: str):
    return BM25Retriever(pkl_path)


@st.cache_resource
def load_vector_retriever(config: Dict[str, Any]):
    return VectorRetriever(config)


@st.cache_resource
def load_graph_retriever(config: Dict[str, Any]):
    return GraphRetriever(config)


@st.cache_resource
def load_reranker(config: Dict[str, Any]):
    return Reranker(config)


@st.cache_resource
def load_diagnostic_agent(config: Dict[str, Any]):
    return DiagnosticAgent(config)


@st.cache_resource
def load_query_expander():
    return VeterinaryQueryExpander()


@st.cache_data
def load_elements(json_path: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("elements", {})


# ----------------------------------------------------------------------
# Follow-up Question Helpers
# ----------------------------------------------------------------------
def build_followup_questions(query: str, diseases: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    q = (query or "").lower()
    disease_text = " ".join(d.get("disease", "") for d in diseases).lower()

    questions = [
        {
            "key": "duration",
            "kind": "mcq",
            "label": "How long has this been going on?",
            "options": ["Less than 12 hours", "12-24 hours", "1-3 days", "More than 3 days", "Not sure"],
        },
        {
            "key": "severity",
            "kind": "slider",
            "label": "How severe does it seem right now?",
            "min_value": 1,
            "max_value": 10,
            "value": 5,
        },
    ]

    if any(term in q for term in ["vomit", "vomiting", "diarr", "stool", "bloody", "abdomen"]) or any(term in disease_text for term in ["gastro", "enteritis", "pancreatitis"]):
        questions.append({
            "key": "gut_status",
            "kind": "mcq",
            "label": "Which best matches the gut-related signs?",
            "options": ["Vomiting only", "Diarrhea only", "Both vomiting and diarrhea", "Bloody stool or vomit", "None of these", "Other"],
        })

    if any(term in q for term in ["breath", "cough", "resp", "pant"]) or any(term in disease_text for term in ["respiratory", "pneumonia"]):
        questions.append({
            "key": "breathing_status",
            "kind": "mcq",
            "label": "How is the breathing right now?",
            "options": ["Normal", "Faster than normal", "Labored / difficult", "Coughing present", "Not sure", "Other"],
        })

    if any(term in q for term in ["urine", "urination", "pee", "kidney"]) or any(term in disease_text for term in ["renal", "urinary"]):
        questions.append({
            "key": "urinary_status",
            "kind": "mcq",
            "label": "Any urinary changes?",
            "options": ["Normal", "Straining", "Going more often", "Going less often", "Blood in urine", "Other"],
        })

    if len(questions) < 4:
        questions.append({
            "key": "appetite",
            "kind": "mcq",
            "label": "What about appetite and water intake?",
            "options": ["Eating and drinking normally", "Eating less", "Not eating", "Drinking more than usual", "Drinking less than usual", "Other"],
        })

    return questions[:4]


def render_followup_questions(questions: List[Dict[str, Any]]) -> Tuple[List[str], str]:
    structured_answers = []
    comments = st.text_area(
        "Other comments or extra context",
        height=120,
        key="followup_comments"
    )

    for q in questions:
        st.markdown(f"**{q['label']}**")
        if q["kind"] == "slider":
            value = st.slider(
                q["label"],
                min_value=q["min_value"],
                max_value=q["max_value"],
                value=q.get("value", q["min_value"]),
                key=f"followup_{q['key']}"
            )
            structured_answers.append(f"{q['label']}: {value}/10")
        else:
            selected = st.radio(
                q["label"],
                q["options"],
                horizontal=False,
                key=f"followup_{q['key']}"
            )
            if selected == "Other":
                other_value = st.text_input(
                    f"Add details for: {q['label']}",
                    key=f"followup_other_{q['key']}"
                ).strip()
                selected = other_value or "Other"
            structured_answers.append(f"{q['label']}: {selected}")

    return structured_answers, comments.strip()


# ----------------------------------------------------------------------
# UI Helpers (show full text, all candidates)
# ----------------------------------------------------------------------
def show_full_results(title: str, results: List[Dict], score_key: str = "score"):
    """Display all results with full text, no truncation."""
    if not results:
        return
    with st.expander(f"{title} ({len(results)} candidates)"):
        for i, r in enumerate(results, 1):
            st.markdown(f"**{i}. {r.get('element_id')}** ({score_key}: {r.get(score_key, 0):.4f})")
            st.write(f"Page: {r.get('page')} | Section: {r.get('section_path', '')}")
            st.text(r.get('text', ''))
            st.divider()

def show_graph_expansion(expansion: Dict[str, Dict], details_map: Dict[str, Dict]):
    """Display graph expansion details for each seed element."""
    if not expansion:
        st.write("No graph expansion performed.")
        return
    with st.expander("🔗 Graph Expansion Details (next/prev, siblings, spatial neighbors, definitions)"):
        for seed_id, rels in expansion.items():
            st.markdown(f"**Seed element:** `{seed_id}`")
            # Show seed's own text if available
            if seed_id in details_map:
                st.text(details_map[seed_id].get('text', '')[:500] + "...")
            # Next/Prev
            if rels.get("next_prev"):
                st.markdown("**Next/Prev elements:**")
                for nid in rels["next_prev"][:10]:  # limit display but show full text
                    if nid in details_map:
                        st.write(f"- `{nid}`: {details_map[nid].get('text', '')[:300]}...")
            # Siblings
            if rels.get("siblings"):
                st.markdown("**Siblings (same section):**")
                for sid in rels["siblings"][:10]:
                    if sid in details_map:
                        st.write(f"- `{sid}`: {details_map[sid].get('text', '')[:300]}...")
            # Spatial neighbors
            if rels.get("spatial_neighbors"):
                st.markdown("**Spatial neighbors (same page, close y):**")
                for snid in rels["spatial_neighbors"][:10]:
                    if snid in details_map:
                        st.write(f"- `{snid}`: {details_map[snid].get('text', '')[:300]}...")
            # Definition elements
            if rels.get("definition_elements"):
                st.markdown("**Definition elements (under same heading):**")
                for did in rels["definition_elements"][:10]:
                    if did in details_map:
                        st.write(f"- `{did}`: {details_map[did].get('text', '')[:300]}...")
            st.divider()


# ----------------------------------------------------------------------
# Streamlit App
# ----------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Vetifi - Hybrid RAG with Full Transparency & Follow-up",
        layout="wide"
    )

    st.title("🐾 Vetifi - Veterinary Diagnostic Assistant")
    st.markdown(
        "**Improved pipeline:** Query Expansion → Round 1 Retrieval → Graph Expansion → Post-Graph MedCPT Reranker "
        "→ Disease Prediction → **Structured Follow-up** → Round 2 Disease Retrieval → Final Answer"
    )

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
        query_expander = load_query_expander()
        retrieval_pipeline = RetrievalPipeline(
            config=config,
            bm25_ret=bm25_ret,
            keyword_ret=keyword_ret,
            vector_ret=vector_ret,
            graph_ret=graph_ret,
            reranker=reranker
        )
    except Exception as e:
        st.error(f"Initialization failed: {e}")
        return

    # Initialize session state
    if "stage" not in st.session_state:
        st.session_state.stage = "query"
        st.session_state.query = ""
        st.session_state.round1 = None
        st.session_state.round2 = None
        st.session_state.query_analysis = None
        st.session_state.disease_hypotheses = []
        st.session_state.follow_up_text = ""
        st.session_state.final_diagnosis = ""

    # ---------- Stage: Query ----------
    if st.session_state.stage == "query":
        query = st.text_area("Describe the symptoms or condition:", height=150)

        col1, col2 = st.columns([1, 5])
        with col1:
            run_button = st.button("Start Diagnosis")

        if run_button and query.strip():
            st.session_state.query = query

            with st.spinner("Retrieving and analyzing (Round 1)..."):
                try:
                    analysis = query_expander.expand(query)
                    expanded_terms = analysis["expanded_terms"]
                    species = analysis["species"]

                    round1 = retrieval_pipeline.run_retrieval_round(
                        query=query,
                        expanded_terms=expanded_terms,
                        vector_query=query,
                        debug_label="Round 1 Symptom Retrieval"
                    )

                    disease_hypotheses = diagnostic_agent.predict_diseases(
                        query=query,
                        context=round1["context"]
                    )

                    # Store round1 results and move to follow-up stage
                    st.session_state.query_analysis = analysis
                    st.session_state.round1 = round1
                    st.session_state.disease_hypotheses = disease_hypotheses
                    st.session_state.stage = "followup"
                    st.rerun()

                except Exception as e:
                    st.error(f"Error during Round 1: {e}")

    # ---------- Stage: Follow-up (before Round 2) ----------
    elif st.session_state.stage == "followup":
        st.subheader("🔍 Step 1: Initial Findings & Follow-up Questions")

        # Show query analysis and disease hypotheses
        analysis = st.session_state.query_analysis or {}
        round1 = st.session_state.round1 or {}
        disease_hypotheses = st.session_state.disease_hypotheses or []

        with st.expander("Query analysis", expanded=True):
            st.write(f"**Original query:** {analysis.get('original_query', '')}")
            st.write(f"**Detected species:** {analysis.get('species', 'Not detected')}")
            st.write(f"**Expanded terms:** {analysis.get('expanded_terms', [])}")

        st.markdown("### 📋 Preliminary disease hypotheses (Round 1 LLM)")
        if disease_hypotheses:
            for d in disease_hypotheses:
                st.markdown(f"- **{d.get('disease')}** (*{d.get('likelihood')}*): {d.get('why')}")
        else:
            st.write("No specific diseases predicted. The system will proceed with general retrieval.")

        # Show Round 1 retrieval results in full detail
        show_full_results("Round 1 - BM25 results", round1.get("bm25", []), score_key="score")
        show_full_results("Round 1 - Keyword results", round1.get("keyword", []), score_key="score")
        show_full_results("Round 1 - Vector results", round1.get("vector", []), score_key="score")
        show_full_results("Round 1 - Fused (RRF)", round1.get("fused", []), score_key="rrf_score")
        show_full_results("Round 1 - Post-graph reranked candidates", round1.get("post_graph_reranked", []), score_key="rerank_score")
        show_full_results("Round 1 - Reranked final evidence", round1.get("reranked", []), score_key="rerank_score")
        show_graph_expansion(round1.get("graph_expansion", {}), round1.get("expanded_details", {}))

        # Ask for follow-up before Round 2 retrieval
        st.markdown("---")
        st.markdown("### 📝 Follow-up questions before the second retrieval")
        followup_questions = build_followup_questions(
            st.session_state.query,
            st.session_state.disease_hypotheses
        )
        structured_answers, extra_comments = render_followup_questions(followup_questions)
        follow_up = "\n".join(answer for answer in structured_answers if answer)
        if extra_comments:
            follow_up = (follow_up + "\nOther comments: " + extra_comments).strip()

        col1, col2 = st.columns([1, 5])
        with col1:
            proceed = st.button("Continue to Final Diagnosis (Round 2)")

        if proceed:
            st.session_state.follow_up_text = follow_up
            with st.spinner("Running disease‑specific retrieval and generating final answer..."):
                try:
                    round2 = retrieval_pipeline.run_disease_round(
                        original_query=st.session_state.query,
                        species=st.session_state.query_analysis.get("species"),
                        diseases=st.session_state.disease_hypotheses,
                        follow_up_text=follow_up
                    )
                    final_context = round2["context"] if round2["context"].strip() else round1["context"]
                    final_diagnosis = diagnostic_agent.diagnose(
                        query=st.session_state.query,
                        context=final_context,
                        disease_hypotheses=st.session_state.disease_hypotheses
                    )
                    st.session_state.round2 = round2
                    st.session_state.final_diagnosis = final_diagnosis
                    st.session_state.stage = "diagnosis"
                    st.rerun()
                except Exception as e:
                    st.error(f"Error during Round 2: {e}")

    # ---------- Stage: Diagnosis (final answer) ----------
    elif st.session_state.stage == "diagnosis":
        st.subheader("🩺 Final Diagnosis & Recommendations")
        st.write(st.session_state.final_diagnosis)

        # Show Round 2 details if available
        round2 = st.session_state.round2 or {}
        if round2:
            with st.expander("Round 2 - Disease-specific retrieval details"):
                st.write("**Queries used:**", round2.get("disease_queries", []))
                show_full_results("BM25 results", round2.get("bm25", []), score_key="score")
                show_full_results("Keyword results", round2.get("keyword", []), score_key="score")
                show_full_results("Vector results", round2.get("vector", []), score_key="score")
                show_full_results("Fused (RRF)", round2.get("fused", []), score_key="rrf_score")
                show_full_results("Post-graph reranked candidates", round2.get("post_graph_reranked", []), score_key="rerank_score")
                show_full_results("Reranked final evidence", round2.get("reranked", []), score_key="rerank_score")
                show_graph_expansion(round2.get("graph_expansion", {}), round2.get("expanded_details", {}))

        if st.button("New Query"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


if __name__ == "__main__":
    main()