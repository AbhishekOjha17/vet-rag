import json
import yaml
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

import streamlit as st

# Vector search
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F

# Graph
from neo4j import GraphDatabase

# Reranking
from sentence_transformers import CrossEncoder

# LLM
import google.generativeai as genai

# ----------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------
CONFIG_PATH = "config.yaml"


def load_config():
    if not Path(CONFIG_PATH).exists():
        raise FileNotFoundError(f"{CONFIG_PATH} not found. Please create it with your credentials.")
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


# ----------------------------------------------------------------------
# 2. MedCPT Query Encoder
# ----------------------------------------------------------------------
class MedCPTQueryEncoder:
    def __init__(self, model_name="ncbi/MedCPT-Query-Encoder"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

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
# 3. Vector Retriever (Qdrant)
# ----------------------------------------------------------------------
class VectorRetriever:
    def __init__(self, config):
        q = config["qdrant"]
        self.client = QdrantClient(url=q["url"], api_key=q["api_key"], timeout=60)
        self.collection = q["collection_name"]
        self.encoder = MedCPTQueryEncoder()
        self.limit = config["retrieval"]["vector_limit"]

    def search(self, query: str, filter_type: str = None) -> List[Dict]:
        query_vec = self.encoder.encode(query)
        query_filter = None

        if filter_type:
            query_filter = Filter(
                must=[FieldCondition(key="type", match=MatchValue(value=filter_type))]
            )

        try:
            results = self.client.query_points(
                collection_name=self.collection,
                query=query_vec.tolist(),
                limit=self.limit,
                query_filter=query_filter,
                with_payload=True
            ).points
        except AttributeError:
            results = self.client.search(
                collection_name=self.collection,
                query_vector=query_vec.tolist(),
                limit=self.limit,
                query_filter=query_filter,
                with_payload=True
            )

        return [
            {
                "element_id": hit.payload["element_id"],
                "text": hit.payload["text"],
                "score": hit.score,
                "payload": hit.payload
            }
            for hit in results
        ]


# ----------------------------------------------------------------------
# 4. Graph Retriever (Neo4j / Memgraph via neo4j driver)
# ----------------------------------------------------------------------
class GraphRetriever:
    def __init__(self, config):
        m = config["memgraph"]
        self.driver = GraphDatabase.driver(m["uri"], auth=(m["user"], m["password"]))
        self.spatial_threshold = config["retrieval"]["spatial_threshold"]
        self.expand_depth = config["retrieval"]["graph_expand_depth"]

    def close(self):
        self.driver.close()

    def expand_context(self, element_ids: List[str]) -> Dict[str, Dict]:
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
                    "next_prev": record["next_prev"],
                    "siblings": record["siblings"],
                    "ancestors": record["ancestors"],
                    "spatial_neighbors": record["spatial_neighbors"]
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
# 5. Reranker (Cross-Encoder)
# ----------------------------------------------------------------------
class Reranker:
    def __init__(self, config):
        r = config["reranker"]
        self.model = CrossEncoder(r["model_name"], device=r["device"])
        self.top_k = config["retrieval"]["final_context_limit"]

    def rerank(self, query: str, candidates: List[Dict]) -> List[Dict]:
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)

        for i, score in enumerate(scores):
            candidates[i]["rerank_score"] = float(score)

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:self.top_k]


# ----------------------------------------------------------------------
# 6. Follow-up Generator (Gemini)
# ----------------------------------------------------------------------
class FollowupGenerator:
    def __init__(self, config):
        genai.configure(api_key=config["gemini"]["api_key"])
        self.model = genai.GenerativeModel(config["gemini"]["model"])
        self.max_questions = config["followup"]["max_questions"]

    def generate(self, query: str, context: str) -> Dict:
        prompt = f"""
You are a veterinary diagnostic assistant. Based on the user's query and the retrieved textbook excerpts, generate a list of follow-up questions needed to make a confident diagnosis.

User query: {query}

Retrieved context:
{context}

Return a JSON array of questions. Each question must have:
- "id": string (unique)
- "type": one of ["mcq", "range", "boolean", "text"]
- "text": the question text
- "options": list of strings (for mcq)
- "min": number (for range)
- "max": number (for range)

Limit to {self.max_questions} questions. Focus on differentiating key symptoms, species, lab values, or history.
Output only valid JSON, no extra text.
"""
        response = self.model.generate_content(prompt)
        text = response.text.strip()

        if text.startswith("```json"):
            text = text[7:]
        if text.endswith("```"):
            text = text[:-3]

        try:
            questions = json.loads(text)
            if not isinstance(questions, list):
                questions = []
        except Exception:
            questions = []

        return {"questions": questions}


# ----------------------------------------------------------------------
# 7. Diagnostic Agent
# ----------------------------------------------------------------------
SYSTEM_INSTRUCTION = """VETIFI VETERINARY DIAGNOSTIC AGENT

Provide accurate, concise disease identification grounded in the textbook data.

Rules:
- Be compact and structured.
- Use only textbook-grounded information.
- If follow-up data changes the likely diagnosis, adapt accordingly.
- If textbook coverage is insufficient, say so clearly.
- Provide diagnosis, confidence, evidence, and action.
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

        user_message += f"\nRelevant textbook excerpts:\n{context}\n\nDiagnose."

        response = self.model.generate_content(
            user_message,
            generation_config={
                "temperature": self.temperature,
                "max_output_tokens": self.max_tokens,
            }
        )
        return response.text


# ----------------------------------------------------------------------
# 8. Orchestrator
# ----------------------------------------------------------------------
class DiagnosticOrchestrator:
    def __init__(self, config):
        self.config = config
        self.vector_retriever = VectorRetriever(config)
        self.graph_retriever = GraphRetriever(config)
        self.reranker = Reranker(config)
        self.followup_gen = FollowupGenerator(config)
        self.diagnostic_agent = DiagnosticAgent(config)

    def _expand_and_merge(self, vector_results: List[Dict]) -> List[Dict]:
        element_ids = [r["element_id"] for r in vector_results]
        expansion = self.graph_retriever.expand_context(element_ids)

        all_ids = set(element_ids)
        for elem_id, rels in expansion.items():
            all_ids.update(rels.get("next_prev", []))
            all_ids.update(rels.get("siblings", []))
            all_ids.update(rels.get("spatial_neighbors", []))

        details = self.graph_retriever.fetch_element_details(list(all_ids))
        detail_map = {d["element_id"]: d for d in details}

        combined = []
        w_sim = self.config["retrieval"]["similarity_weight"]
        w_hier = self.config["retrieval"]["hierarchy_weight"]
        w_spat = self.config["retrieval"]["spatial_weight"]

        for res in vector_results:
            combined.append({
                "element_id": res["element_id"],
                "text": res["text"],
                "score": res["score"] * w_sim,
                "source": "vector"
            })

            for rel_id in expansion.get(res["element_id"], {}).get("siblings", []):
                if rel_id in detail_map and not any(c["element_id"] == rel_id for c in combined):
                    combined.append({
                        "element_id": rel_id,
                        "text": detail_map[rel_id]["text"],
                        "score": res["score"] * w_hier,
                        "source": "sibling"
                    })

            for rel_id in expansion.get(res["element_id"], {}).get("next_prev", []):
                if rel_id in detail_map and not any(c["element_id"] == rel_id for c in combined):
                    combined.append({
                        "element_id": rel_id,
                        "text": detail_map[rel_id]["text"],
                        "score": res["score"] * w_spat,
                        "source": "spatial"
                    })

        unique = {}
        for item in combined:
            eid = item["element_id"]
            if eid not in unique or item["score"] > unique[eid]["score"]:
                unique[eid] = item

        return list(unique.values())

    def process_query(self, query: str, answers: dict = None):
        vector_results = self.vector_retriever.search(query)
        if not vector_results:
            return {"error": "No relevant information found in the vector database."}

        expanded = self._expand_and_merge(vector_results)
        reranked = self.reranker.rerank(query, expanded)

        context = "\n\n".join([f"[{c['source']}] {c['text']}" for c in reranked])

        if answers is None:
            followup = self.followup_gen.generate(query, context)
            return {
                "followup": followup,
                "context_preview": context[:1500],
                "used_chunks": reranked
            }

        diagnosis = self.diagnostic_agent.diagnose(query, context, answers)
        return {
            "diagnosis": diagnosis,
            "used_chunks": reranked,
            "context_preview": context[:1500]
        }

    def close(self):
        self.graph_retriever.close()


# ----------------------------------------------------------------------
# 9. Streamlit helpers
# ----------------------------------------------------------------------
@st.cache_resource
def get_orchestrator():
    config = load_config()
    return DiagnosticOrchestrator(config)


def render_question(question: Dict):
    qid = question.get("id", question.get("text", "q"))
    qtype = question.get("type", "text")
    qtext = question.get("text", "Question")

    if qtype == "mcq":
        options = question.get("options", [])
        return st.selectbox(qtext, options, key=f"ans_{qid}")

    if qtype == "boolean":
        return st.radio(qtext, ["Yes", "No"], horizontal=True, key=f"ans_{qid}")

    if qtype == "range":
        qmin = question.get("min", 0)
        qmax = question.get("max", 100)

        if isinstance(qmin, float) or isinstance(qmax, float):
            return st.slider(qtext, float(qmin), float(qmax), float(qmin), key=f"ans_{qid}")
        return st.slider(qtext, int(qmin), int(qmax), int(qmin), key=f"ans_{qid}")

    return st.text_input(qtext, key=f"ans_{qid}")


# ----------------------------------------------------------------------
# 10. Streamlit app
# ----------------------------------------------------------------------
st.set_page_config(page_title="Vetifi Diagnostic Assistant", page_icon="🩺", layout="wide")
st.title("🩺 Vetifi Diagnostic Assistant")
st.caption("Retrieval + graph expansion + reranking + Gemini follow-up / diagnosis")

if "query" not in st.session_state:
    st.session_state.query = ""

if "followup_questions" not in st.session_state:
    st.session_state.followup_questions = []

if "context_preview" not in st.session_state:
    st.session_state.context_preview = ""

if "used_chunks" not in st.session_state:
    st.session_state.used_chunks = []

if "diagnosis" not in st.session_state:
    st.session_state.diagnosis = ""

if "answers" not in st.session_state:
    st.session_state.answers = {}

try:
    orch = get_orchestrator()
except Exception as e:
    st.error(f"Initialization failed: {e}")
    st.stop()

query = st.text_area(
    "Enter case details",
    value=st.session_state.query,
    height=140,
    placeholder="Example: dog with pale gums and weakness"
)

col1, col2 = st.columns(2)

with col1:
    if st.button("Generate Follow-up Questions", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a query first.")
        else:
            with st.spinner("Processing initial query..."):
                try:
                    result = orch.process_query(query.strip())
                    if "error" in result:
                        st.error(result["error"])
                    else:
                        st.session_state.query = query.strip()
                        st.session_state.followup_questions = result["followup"].get("questions", [])
                        st.session_state.context_preview = result.get("context_preview", "")
                        st.session_state.used_chunks = result.get("used_chunks", [])
                        st.session_state.diagnosis = ""
                        st.session_state.answers = {}
                        if st.session_state.followup_questions:
                            st.success("Follow-up questions generated.")
                        else:
                            st.info("No follow-up questions returned.")
                except Exception as e:
                    st.error(f"Error while processing query: {e}")

with col2:
    if st.button("Reset Session", use_container_width=True):
        for key in [
            "query",
            "followup_questions",
            "context_preview",
            "used_chunks",
            "diagnosis",
            "answers"
        ]:
            st.session_state[key] = "" if key in ["query", "context_preview", "diagnosis"] else []
        st.session_state.answers = {}
        st.rerun()

if st.session_state.followup_questions:
    st.subheader("Follow-up Questions")

    answers = {}
    for q in st.session_state.followup_questions:
        qid = q.get("id", q.get("text", "q"))
        answers[qid] = render_question(q)

    if st.button("Get Final Diagnosis", type="primary", use_container_width=True):
        with st.spinner("Generating diagnosis..."):
            try:
                result = orch.process_query(st.session_state.query, answers=answers)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.session_state.answers = answers
                    st.session_state.diagnosis = result.get("diagnosis", "")
                    st.session_state.used_chunks = result.get("used_chunks", [])
                    st.session_state.context_preview = result.get("context_preview", "")
                    st.success("Diagnosis generated.")
            except Exception as e:
                st.error(f"Error while generating diagnosis: {e}")

if st.session_state.diagnosis:
    st.subheader("Diagnosis")
    st.markdown(st.session_state.diagnosis)

with st.expander("Context Preview"):
    if st.session_state.context_preview:
        st.text_area(
            "Retrieved Context",
            value=st.session_state.context_preview,
            height=250,
            disabled=True
        )
    else:
        st.write("No context yet.")

with st.expander("Retrieved Evidence Chunks"):
    if st.session_state.used_chunks:
        for i, chunk in enumerate(st.session_state.used_chunks, 1):
            st.markdown(f"**{i}. Source:** `{chunk.get('source', 'unknown')}`")
            if "score" in chunk:
                st.markdown(f"**Score:** `{chunk['score']:.4f}`")
            if "rerank_score" in chunk:
                st.markdown(f"**Rerank Score:** `{chunk['rerank_score']:.4f}`")
            st.write(chunk.get("text", ""))
            st.divider()
    else:
        st.write("No chunks available.")