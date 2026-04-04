"""
Cross-encoder reranking for retrieved chunks.
"""

from sentence_transformers import CrossEncoder
import yaml

class Reranker:
    def __init__(self, config):
        model_name = config['reranker']['model_name']
        self.device = config['reranker']['device']
        self.model = CrossEncoder(model_name, device=self.device)

    def rerank(self, query: str, candidates: list, top_k: int) -> list:
        """
        candidates: list of dicts with 'text' field.
        Returns list sorted by relevance score descending.
        """
        if not candidates:
            return []
        pairs = [(query, c['text']) for c in candidates]
        scores = self.model.predict(pairs)
        for i, score in enumerate(scores):
            candidates[i]['rerank_score'] = float(score)
        candidates.sort(key=lambda x: x['rerank_score'], reverse=True)
        return candidates[:top_k]