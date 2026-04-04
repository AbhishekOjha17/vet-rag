"""
Main pipeline: vector search → graph expansion → rerank → follow-up generation → final diagnosis.
"""

import yaml
from vector_retriever import VectorRetriever
from graph_retriever import GraphRetriever
from reranker import Reranker
from followup_generator import FollowupGenerator
from diagnostic_agent import DiagnosticAgent

class DiagnosticOrchestrator:
    def __init__(self, config_path="config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.vector_retriever = VectorRetriever(self.config)
        self.graph_retriever = GraphRetriever(self.config)
        self.reranker = Reranker(self.config)
        self.followup_gen = FollowupGenerator(self.config)
        self.diagnostic_agent = DiagnosticAgent(self.config)

    def _expand_and_merge(self, vector_results):
        """Expand each vector result with graph neighbors and deduplicate."""
        element_ids = [r['element_id'] for r in vector_results]
        expansion = self.graph_retriever.expand_context(element_ids)
        all_ids = set(element_ids)
        for elem_id, rels in expansion.items():
            all_ids.update(rels.get('next_prev', []))
            all_ids.update(rels.get('siblings', []))
            all_ids.update(rels.get('spatial_neighbors', []))
        # Fetch details for all unique IDs
        all_details = self.graph_retriever.fetch_element_details(list(all_ids))
        # Build map for quick lookup
        detail_map = {d['element_id']: d for d in all_details}
        # Assign combined scores (simple: inherit vector score for original, lower for others)
        combined = []
        for res in vector_results:
            combined.append({
                'element_id': res['element_id'],
                'text': res['text'],
                'score': res['score'] * self.config['retrieval']['similarity_weight'],
                'source': 'vector'
            })
            # Add siblings, etc. with reduced weight
            for rel_id in expansion.get(res['element_id'], {}).get('siblings', []):
                if rel_id in detail_map and rel_id not in [c['element_id'] for c in combined]:
                    combined.append({
                        'element_id': rel_id,
                        'text': detail_map[rel_id]['text'],
                        'score': res['score'] * self.config['retrieval']['hierarchy_weight'],
                        'source': 'sibling'
                    })
            for rel_id in expansion.get(res['element_id'], {}).get('next_prev', []):
                if rel_id in detail_map and rel_id not in [c['element_id'] for c in combined]:
                    combined.append({
                        'element_id': rel_id,
                        'text': detail_map[rel_id]['text'],
                        'score': res['score'] * self.config['retrieval']['spatial_weight'],
                        'source': 'spatial'
                    })
        # Remove duplicates by element_id (keep highest score)
        unique = {}
        for item in combined:
            eid = item['element_id']
            if eid not in unique or item['score'] > unique[eid]['score']:
                unique[eid] = item
        return list(unique.values())

    def process_query(self, query: str, answers: dict = None):
        """
        Main entry point.
        - First call (answers=None): returns follow-up questions.
        - Second call (with answers): returns diagnosis.
        """
        # Step 1: Vector search
        vector_results = self.vector_retriever.search(query)
        if not vector_results:
            return {"error": "No relevant information found."}
        # Step 2: Graph expansion
        expanded = self._expand_and_merge(vector_results)
        # Step 3: Rerank
        reranked = self.reranker.rerank(query, expanded, self.config['retrieval']['final_context_limit'])
        context = "\n\n".join([f"[{c['source']}] {c['text']}" for c in reranked])
        # Step 4: If no answers, generate follow-up questions
        if answers is None:
            followup = self.followup_gen.generate(query, context)
            return {"followup": followup, "context_preview": context[:500]}
        else:
            diagnosis = self.diagnostic_agent.diagnose(query, context, answers)
            return {"diagnosis": diagnosis, "used_chunks": reranked}

    def close(self):
        self.graph_retriever.close()