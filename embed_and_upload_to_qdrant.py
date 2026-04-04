"""
Embed text elements from merged Merck Manual JSON using MedCPT,
upload to Qdrant Cloud, and save embeddings into the JSON.
"""
import os
import dotenv
dotenv.load_dotenv()
import json
import uuid
from pathlib import Path
from typing import Dict, List, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    PayloadSchemaType,
)
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
import numpy as np

# ============================================================================
# CONFIGURATION
# ============================================================================

# Qdrant Cloud settings (provided)
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "merck_manual_elements"

# MedCPT models
DOC_MODEL_NAME = "ncbi/MedCPT-Article-Encoder"
QUERY_MODEL_NAME = "ncbi/MedCPT-Query-Encoder"

# Element types to include
INCLUDE_TYPES = {"NarrativeText", "Title", "ListItem", "Table", "Header"}

# Batch size for embedding and upload
BATCH_SIZE = 32

# ============================================================================
# MEDCPT EMBEDDER (same as your test script)
# ============================================================================

class MedCPTEmbedder:
    def __init__(self):
        print("Loading MedCPT models...")
        self.doc_tokenizer = AutoTokenizer.from_pretrained(DOC_MODEL_NAME)
        self.doc_model = AutoModel.from_pretrained(DOC_MODEL_NAME)
        self.query_tokenizer = AutoTokenizer.from_pretrained(QUERY_MODEL_NAME)
        self.query_model = AutoModel.from_pretrained(QUERY_MODEL_NAME)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.doc_model.to(self.device)
        self.query_model.to(self.device)
        print(f"Models loaded on {self.device}")

    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def encode_docs(self, texts: List[str]) -> np.ndarray:
        """Encode a batch of documents (elements)."""
        encoded = self.doc_tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512
        ).to(self.device)
        with torch.no_grad():
            output = self.doc_model(**encoded)
        embeddings = self.mean_pooling(output, encoded["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().numpy()

    def encode_query(self, text: str) -> np.ndarray:
        """Encode a single query."""
        encoded = self.query_tokenizer(
            [text],
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512
        ).to(self.device)
        with torch.no_grad():
            output = self.query_model(**encoded)
        embedding = self.mean_pooling(output, encoded["attention_mask"])
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding[0].cpu().numpy()

# ============================================================================
# UTILITIES
# ============================================================================

def build_element_to_section_map(hierarchy: Dict) -> Dict[str, Dict]:
    """Map each element_id to its section path, title, and level."""
    elem_map = {}

    def traverse(section):
        section_id = section.get("section_id")
        section_path = section.get("section_path", "")
        section_title = section.get("title", "")
        section_level = section.get("level", 0)

        for elem_id in section.get("elements", []):
            elem_map[elem_id] = {
                "section_id": section_id,
                "section_path": section_path,
                "section_title": section_title,
                "section_level": section_level,
            }

        for child_id in section.get("children", []):
            if child_id in hierarchy:
                traverse(hierarchy[child_id])

    # Start from root
    if "root" in hierarchy:
        traverse(hierarchy["root"])
    return elem_map

def extract_text_from_element(elem: Dict) -> Optional[str]:
    """Extract plain text from an element (handles tables)."""
    if elem.get("type") == "Table":
        # Try to get text from HTML or raw text
        html = elem.get("table_html")
        if html:
            # Very simple HTML to text (strip tags)
            import re
            text = re.sub(r'<[^>]+>', ' ', html)
            text = ' '.join(text.split())
            return text
        else:
            return elem.get("text", "")
    else:
        return elem.get("text", "")

def get_payload_for_element(elem_id: str, elem: Dict, section_info: Dict) -> Dict:
    """Prepare Qdrant payload (metadata)."""
    meta = elem.get("metadata", {})
    payload = {
        "element_id": elem_id,
        "text": elem.get("text", ""),
        "type": elem.get("type", ""),
        "page_number": meta.get("page_number"),
        "section_id": section_info.get("section_id"),
        "section_path": section_info.get("section_path", ""),
        "section_title": section_info.get("section_title", ""),
        "section_level": section_info.get("section_level", 0),
    }
    # Add coordinates if present
    coords = elem.get("spatial_coordinates")
    if coords:
        payload["x1"] = coords.get("x1")
        payload["y1"] = coords.get("y1")
        payload["x2"] = coords.get("x2")
        payload["y2"] = coords.get("y2")
    return payload

# ============================================================================
# MAIN PROCESSING
# ============================================================================

def main():
    # 1. Find the latest merged JSON
    output_dir = Path("./output")
    json_files = list(output_dir.glob("merged_manual_*.json"))
    if not json_files:
        print("No merged_manual_*.json found. Run merge_existing_jsons.py first.")
        return
    json_path = max(json_files, key=lambda p: p.stat().st_mtime)
    print(f"Loading merged JSON: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 2. Build element -> section mapping
    hierarchy = data.get("hierarchy", {})
    elem_to_section = build_element_to_section_map(hierarchy)
    print(f"Built section map for {len(elem_to_section)} elements")

    # 3. Collect elements that have text and are of relevant types
    elements = data.get("elements", {})
    eligible = []
    for elem_id, elem in elements.items():
        if elem.get("type") not in INCLUDE_TYPES:
            continue
        text = extract_text_from_element(elem)
        if not text or len(text.strip()) < 10:  # skip very short
            continue
        eligible.append((elem_id, elem, text))

    print(f"Found {len(eligible)} eligible elements for embedding")

    if not eligible:
        print("No elements to embed. Exiting.")
        return

    # 4. Initialize MedCPT embedder
    embedder = MedCPTEmbedder()

    # 5. Initialize Qdrant cloud client
    print("Connecting to Qdrant Cloud...")
    qdrant_client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=60,
        check_compatibility=False
    )

    # 6. Create collection if not exists
    collections = qdrant_client.get_collections().collections
    existing_names = [c.name for c in collections]
    if COLLECTION_NAME not in existing_names:
        print(f"Creating collection '{COLLECTION_NAME}' with size 768")
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=768,
                distance=Distance.COSINE
            )
        )
        # Optional: create payload indexes for filtering
        for field in ["type", "section_id", "page_number"]:
            try:
                qdrant_client.create_payload_index(
                    collection_name=COLLECTION_NAME,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD
                )
            except Exception:
                pass
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists")

    # 7. Process in batches: generate embeddings, upload, update JSON
    print("Generating embeddings and uploading...")
    points = []
    updated_elements = 0

    for i in range(0, len(eligible), BATCH_SIZE):
        batch = eligible[i:i+BATCH_SIZE]
        batch_texts = [item[2] for item in batch]

        # Generate embeddings
        embeddings = embedder.encode_docs(batch_texts)

        # Create points and update JSON
        for (elem_id, elem, text), emb in zip(batch, embeddings):
            # Get section info
            sec_info = elem_to_section.get(elem_id, {})
            # Prepare Qdrant point
            point_id = str(uuid.uuid4())  # random ID, but we also store element_id in payload
            payload = get_payload_for_element(elem_id, elem, sec_info)
            point = PointStruct(
                id=point_id,
                vector=emb.tolist(),
                payload=payload
            )
            points.append(point)

            # Store embedding in JSON element
            elem["embedding"] = emb.tolist()
            updated_elements += 1

        # Upload batch
        qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"  Uploaded batch {i//BATCH_SIZE + 1}/{(len(eligible)-1)//BATCH_SIZE + 1}")
        points = []  # clear for next batch

    print(f"Uploaded {updated_elements} elements to Qdrant")

    # 8. Save updated JSON with embeddings
    updated_json_path = json_path.parent / f"{json_path.stem}_with_embeddings.json"
    with open(updated_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved updated JSON with embeddings to: {updated_json_path}")

    # 9. Optional: quick test query
    print("\nTesting a sample query...")
    test_query = "What are the causes of anemia in dogs?"
    query_vec = embedder.encode_query(test_query)
    results = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vec.tolist(),
        limit=3,
        with_payload=True
    )
    for hit in results:
        print(f"  Score: {hit.score:.4f}")
        print(f"  Text: {hit.payload['text'][:150]}...")
        print(f"  Section: {hit.payload.get('section_path', 'N/A')}")
        print()

    print("✅ Done.")

if __name__ == "__main__":
    main()