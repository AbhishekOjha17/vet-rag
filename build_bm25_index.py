#!/usr/bin/env python3
"""
Build BM25 index from merged Merck Manual JSON.
Saves tokenized corpus, BM25 object, and element metadata.
"""

import json
import pickle
import re
from pathlib import Path
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi

def preprocess_text(text: str) -> List[str]:
    """Tokenize and normalize text for BM25 (lowercase, remove punctuation)."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = text.split()
    return tokens

def build_index(json_path: str, output_pkl: str = "bm25_index.pkl"):
    print(f"Loading merged JSON from {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    elements = data.get('elements', {})
    # Include only relevant types
    include_types = {"NarrativeText", "Title", "ListItem", "Table"}
    corpus = []
    metadata = []  # list of dicts with element_id, text, page, section_path

    for elem_id, elem in elements.items():
        elem_type = elem.get('type')
        if elem_type not in include_types:
            continue
        text = elem.get('text', '')
        if not text or len(text.strip()) < 10:
            continue
        # Prepend section path for better context
        section_path = elem.get('section_path', '')
        full_text = f"{section_path}. {text}" if section_path else text
        tokens = preprocess_text(full_text)
        if not tokens:
            continue
        corpus.append(tokens)
        metadata.append({
            'element_id': elem_id,
            'text': text,
            'page': elem.get('metadata', {}).get('page_number'),
            'section_path': section_path,
            'type': elem_type
        })

    print(f"Indexing {len(corpus)} elements")
    bm25 = BM25Okapi(corpus)

    # Save everything
    with open(output_pkl, 'wb') as f:
        pickle.dump({
            'bm25': bm25,
            'metadata': metadata,
            'corpus': corpus
        }, f)
    print(f"✅ BM25 index saved to {output_pkl}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python build_bm25_index.py <merged_json_path> [output_pkl]")
        sys.exit(1)
    json_path = sys.argv[1]
    out_pkl = sys.argv[2] if len(sys.argv) > 2 else "bm25_index.pkl"
    build_index(json_path, out_pkl)