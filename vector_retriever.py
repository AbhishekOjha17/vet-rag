"""
Qdrant vector search using MedCPT query encoder.
"""

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F
import yaml

class MedCPTQueryEncoder:
    def __init__(self, model_name="ncbi/MedCPT-Query-Encoder"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def encode(self, text: str) -> np.ndarray:
        encoded = self.tokenizer([text], padding=True, truncation=True, return_tensors="pt", max_length=512).to(self.device)
        with torch.no_grad():
            output = self.model(**encoded)
        embedding = self.mean_pooling(output, encoded["attention_mask"])
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding[0].cpu().numpy()

class VectorRetriever:
    def __init__(self, config):
        self.client = QdrantClient(url=config['qdrant']['url'], api_key=config['qdrant']['api_key'], timeout=60)
        self.collection = config['qdrant']['collection_name']
        self.encoder = MedCPTQueryEncoder()
        self.limit = config['retrieval']['vector_limit']

    def search(self, query: str, filter_type: str = None) -> list:
        """Return list of dicts with element_id, text, score, payload."""
        query_vec = self.encoder.encode(query)
        query_filter = None
        if filter_type:
            query_filter = Filter(must=[FieldCondition(key="type", match=MatchValue(value=filter_type))])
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