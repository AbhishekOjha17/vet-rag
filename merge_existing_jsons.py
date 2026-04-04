import json
from pathlib import Path
from datetime import datetime

def merge_existing_jsons(json_folder="./output", output_folder="./output"):
    """Merge existing JSON files from a folder"""
    
    json_files = sorted(Path(json_folder).glob("chunk_*.json"))
    
    if not json_files:
        print("No chunk_*.json files found")
        return
    
    print(f"Found {len(json_files)} JSON files to merge")
    
    merged = {
        "document_info": {
            "title": "Merck Manual - Circulatory System (Complete)",
            "pages": "1-154",
            "total_elements": 0,
            "total_sections": 0,
            "total_tables": 0,
            "total_images": 0,
            "chunks_merged": len(json_files)
            # here
        },
        "elements": {},
        "hierarchy": {},
        "tables": {},
        "images": {},
        "spatial_index": {},
        "metadata": {
            "extraction_date": datetime.now().isoformat(),
            "chunks_processed": len(json_files)
        }
    }
    
    merged["hierarchy"]["root"] = {
        "section_id": "root",
        "section_type": "document",
        "title": "Merck Manual - Circulatory System (Complete)",
        "level": 0,
        "page_start": 1,
        "page_end": 154,
        "parent_id": None,
        "children": [],
        "elements": [],
        "section_path": ""
    }
    
    all_section_ids = []
    
    for i, json_file in enumerate(json_files):
        print(f"\nProcessing {json_file.name}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Calculate page offset for this chunk
        if i == 0:
            page_offset = 0
        elif i <= 5:
            page_offset = i * 22
        else:
            page_offset = (6 * 22) + 14
        
        # Merge elements
        for elem_id, elem in data.get("elements", {}).items():
            new_id = f"chunk{i}_{elem_id}"
            if "metadata" in elem and "page_number" in elem["metadata"]:
                if isinstance(elem["metadata"]["page_number"], int):
                    elem["metadata"]["page_number"] += page_offset
            merged["elements"][new_id] = elem
        
        # Merge sections
        for sec_id, sec in data.get("hierarchy", {}).items():
            if sec_id == "root":
                continue
            new_id = f"chunk{i}_{sec_id}"
            if "page_start" in sec and isinstance(sec["page_start"], int):
                sec["page_start"] += page_offset
            if "page_end" in sec and isinstance(sec["page_end"], int):
                sec["page_end"] += page_offset
            merged["hierarchy"][new_id] = sec
            sec["section_id"] = new_id
            sec["parent_id"] = "root"
            all_section_ids.append(new_id)
        
        # Merge tables
        for table_id, table in data.get("tables", {}).items():
            new_id = f"chunk{i}_{table_id}"
            if "page_number" in table and isinstance(table["page_number"], int):
                table["page_number"] += page_offset
            merged["tables"][new_id] = table
        
        # Merge images
        for img_id, img in data.get("images", {}).items():
            new_id = f"chunk{i}_{img_id}"
            if "page_number" in img and isinstance(img["page_number"], int):
                img["page_number"] += page_offset
            merged["images"][new_id] = img
        
        # Merge spatial_index (FIXED)
        spatial_index = data.get("spatial_index", {})
        for page_num, items in spatial_index.items():
            # Convert page_num to int if it's string
            if isinstance(page_num, str):
                original_page = int(page_num)
            else:
                original_page = page_num
            
            adjusted_page = original_page + page_offset
            
            # Convert adjusted page to string for JSON key
            adjusted_page_str = str(adjusted_page)
            
            if adjusted_page_str not in merged["spatial_index"]:
                merged["spatial_index"][adjusted_page_str] = []
            
            for item in items:
                item_copy = item.copy()
                # Update element_id to match new merged ID
                if "element_id" in item_copy:
                    item_copy["element_id"] = f"chunk{i}_{item_copy['element_id']}"
                merged["spatial_index"][adjusted_page_str].append(item_copy)
        
        # Update totals
        merged["document_info"]["total_elements"] += data.get("document_info", {}).get("total_elements", 0)
        merged["document_info"]["total_sections"] += data.get("document_info", {}).get("total_sections", 0)
        merged["document_info"]["total_tables"] += data.get("document_info", {}).get("total_tables", 0)
        merged["document_info"]["total_images"] += data.get("document_info", {}).get("total_images", 0)
        
        print(f"   Elements: {data.get('document_info', {}).get('total_elements', 0)}")
        print(f"   Sections: {data.get('document_info', {}).get('total_sections', 0)}")
        print(f"   Spatial index pages: {len(spatial_index)}")
    
    merged["hierarchy"]["root"]["children"] = all_section_ids
    
    output_path = Path(output_folder) / f"merged_manual_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"✅ Merged JSON saved to: {output_path}")
    print(f"   Total elements: {merged['document_info']['total_elements']}")
    print(f"   Total sections: {merged['document_info']['total_sections']}")
    print(f"   Total tables: {merged['document_info']['total_tables']}")
    print(f"   Total images: {merged['document_info']['total_images']}")
    print(f"   Spatial index pages: {len(merged['spatial_index'])}")
    print(f"{'='*60}")
    return output_path

if __name__ == "__main__":
    merge_existing_jsons()