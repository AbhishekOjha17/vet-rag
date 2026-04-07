#!/usr/bin/env python3
"""
Fix missing HAS_SUBSECTION relationships and update parent_id on definition sections.
Run this after importing the merged JSON into Memgraph.
"""

import json
import sys
from gqlalchemy import Memgraph
import os
import dotenv

dotenv.load_dotenv()

MEMGRAPH_HOST = os.getenv("MEMGRAPH_HOST")
MEMGRAPH_PORT = int(os.getenv("MEMGRAPH_PORT"))
MEMGRAPH_USERNAME = os.getenv("MEMGRAPH_USERNAME")
MEMGRAPH_PASSWORD = os.getenv("MEMGRAPH_PASSWORD")

def run_query(connection, query, params=None):
    connection.execute(query, params or {})

def fix_hierarchy(merged_json_path):
    print(f"Loading merged JSON from {merged_json_path}")
    with open(merged_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    hierarchy = data.get('hierarchy', {})
    
    # Connect to Memgraph
    connection = Memgraph(
        host=MEMGRAPH_HOST,
        port=MEMGRAPH_PORT,
        username=MEMGRAPH_USERNAME,
        password=MEMGRAPH_PASSWORD,
        encrypted=True
    )
    
    # Test connection
    try:
        run_query(connection, "RETURN 1")
        print("✅ Connected to Memgraph")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return

    total_rels = 0
    total_parent_updates = 0

    # Iterate over all sections
    for section_id, section in hierarchy.items():
        if section_id == "root":
            continue
            
        children = section.get("children", [])
        if not children:
            continue
            
        # For each child ID (unprefixed), create HAS_SUBSECTION relationship
        for child_id in children:
            # The child section node in Memgraph has a prefixed ID: e.g., chunk4_def_xxx
            # The parent section_id already includes the prefix (e.g., chunk4_sec_xxx)
            # So child's prefixed ID is: parent_prefix + '_' + child_id
            # Extract prefix from parent section_id (e.g., 'chunk4')
            parent_prefix = section_id.split('_')[0]  # gets 'chunk4'
            prefixed_child_id = f"{parent_prefix}_{child_id}"
            
            query = """
                MATCH (parent:Section {section_id: $parent_id})
                MATCH (child:Section {section_id: $child_id})
                MERGE (parent)-[:HAS_SUBSECTION]->(child)
            """
            try:
                run_query(connection, query, {
                    "parent_id": section_id,
                    "child_id": prefixed_child_id
                })
                total_rels += 1
                print(f"  Created HAS_SUBSECTION: {section_id} -> {prefixed_child_id}")
            except Exception as e:
                print(f"  Failed to create {section_id} -> {prefixed_child_id}: {e}")
                
        # Also update parent_id on definition sections (if they point to root)
        # But only if the child is a definition section (section_type = 'definition')
        # and its parent_id is not set correctly
        for child_id in children:
            parent_prefix = section_id.split('_')[0]
            prefixed_child_id = f"{parent_prefix}_{child_id}"
            # Check if this child is a definition section and update its parent_id
            update_query = """
                MATCH (child:Section {section_id: $child_id})
                WHERE child.section_type = 'definition' AND (child.parent_id IS NULL OR child.parent_id = 'root')
                SET child.parent_id = $parent_id
                RETURN child
            """
            result = connection.execute_and_fetch(update_query, {
                "child_id": prefixed_child_id,
                "parent_id": section_id
            })
            if any(result):
                total_parent_updates += 1
                print(f"  Updated parent_id for {prefixed_child_id} -> {section_id}")
    
    print(f"\n✅ Created {total_rels} HAS_SUBSECTION relationships")
    print(f"✅ Updated parent_id for {total_parent_updates} definition sections")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python fix_hierarchy.py <merged_json_path>")
        sys.exit(1)
    fix_hierarchy(sys.argv[1])