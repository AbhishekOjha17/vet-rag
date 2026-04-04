import subprocess
import json
import os
import time
import sys
from pathlib import Path
from datetime import datetime
import shutil


def get_page_count_for_chunk(chunk_index, total_chunks=7):
    """Return page count based on chunk number (last chunk has 14 pages)"""
    if chunk_index == total_chunks:
        return 14  # Last chunk has 14 pages
    else:
        return 22  # First 6 chunks have 22 pages each

def run_command_with_retry(cmd, max_retries=3, delay=10):
    """Run a command with retry logic on failure"""
    for attempt in range(max_retries):
        try:
            print(f"\n[ATTEMPT {attempt+1}/{max_retries}] Running: {' '.join(cmd)}")
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                timeout=600,
                env=os.environ.copy()
            )
            
            if result.returncode == 0:
                print(f"[SUCCESS] Command completed")
                return True, result.stdout
            else:
                print(f"[FAILED] Return code: {result.returncode}")
                print(f"STDERR: {result.stderr[:500]}")
                
                if attempt < max_retries - 1:
                    print(f"[RETRY] Waiting {delay} seconds...")
                    time.sleep(delay)
                else:
                    return False, result.stderr
                    
        except subprocess.TimeoutExpired:
            print(f"[TIMEOUT] Command timed out after 600s")
            if attempt < max_retries - 1:
                print(f"[RETRY] Waiting {delay} seconds...")
                time.sleep(delay)
            else:
                return False, "Timeout expired"
        except Exception as e:
            print(f"[ERROR] {str(e)}")
            if attempt < max_retries - 1:
                print(f"[RETRY] Waiting {delay} seconds...")
                time.sleep(delay)
            else:
                return False, str(e)
    
    return False, "Max retries exceeded"

def process_pdf_chunk(pdf_path, chunk_index, output_dir, total_chunks):
    page_count = get_page_count_for_chunk(chunk_index, total_chunks)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json_output = output_dir / f"chunk_{chunk_index:03d}_{timestamp}.json"
    
    cmd = [
        sys.executable, "main.py",
        str(pdf_path),
        "--start-page", "1",
        "--end-page", str(page_count),
        "--pages-per-chunk", str(page_count)
    ]
    
    print(f"\n{'='*60}")
    print(f"Processing chunk {chunk_index}: {pdf_path.name}")
    print(f"Expected output: {json_output.name}")
    print(f"{'='*60}")
    
    # Run the command here, don't call yourself again
    success, output = run_command_with_retry(cmd, max_retries=3, delay=15)

    
    if success:
        # Find the generated JSON file
        output_files = list(output_dir.glob("merck_manual_extraction_*.json"))
        if output_files:
            latest = max(output_files, key=lambda p: p.stat().st_mtime)
            # Rename to chunk-specific name
            latest.rename(json_output)
            print(f"[SAVED] JSON saved as: {json_output}")
            return True, json_output
        else:
            print(f"[ERROR] No JSON file found after processing")
            return False, None
    else:
        print(f"[FAILED] Chunk {chunk_index} failed after retries")
        return False, None

def merge_json_files(json_files, output_dir):
    """Merge multiple JSON files into one master JSON"""
    
    if not json_files:
        print("[ERROR] No JSON files to merge")
        return None
    
    print(f"\n{'='*60}")
    print(f"Merging {len(json_files)} JSON files")
    print(f"{'='*60}")
    
    merged = {
        "document_info": {
            "title": "Merck Manual - Circulatory System (Complete)",
            "pages": "1-154",  # 7 chunks × 22 pages
            "total_elements": 0,
            "total_sections": 0,
            "total_tables": 0,
            "total_images": 0,
            "extraction_strategy": "hi_res",
            "spatial_detection_enabled": True,
            "colon_partitioning_enabled": True,
            "chunks_merged": len(json_files)
        },
        "elements": {},
        "hierarchy": {},
        "tables": {},
        "images": {},
        "spatial_index": {},
        "metadata": {
            "extraction_date": datetime.now().isoformat(),
            "chunks_processed": len(json_files),
            "notes": "Merged from multiple PDF chunks"
        }
    }
    
    # Track root section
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
    
    chunk_offset = 0
    all_section_ids = []
    
    for i, json_file in enumerate(json_files):
        print(f"\nMerging chunk {i+1}: {json_file.name}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Determine page offset for this chunk
        # Calculate offset based on previous chunks
        if i == 0:
            page_offset = 0
        elif i <= 5:  # First 6 chunks (indices 0-5) have 22 pages
            page_offset = i * 22
        else:  # 7th chunk (index 6) adds only 14 pages
            page_offset = (6 * 22) + 14
        
        # Merge elements with updated page numbers
        for elem_id, elem in data.get("elements", {}).items():
            new_id = f"chunk{i}_{elem_id}"
            
            # Update page number
            if "metadata" in elem and "page_number" in elem["metadata"]:
                original_page = elem["metadata"]["page_number"]
                elem["metadata"]["page_number"] = original_page + page_offset
            
            # Update spatial coordinates (page number in coordinates if present)
            if "spatial_coordinates" in elem and elem["spatial_coordinates"]:
                elem["spatial_coordinates"]["page_number"] = original_page + page_offset
            
            merged["elements"][new_id] = elem
            elem["element_id"] = new_id
        
        # Merge sections with updated page numbers
        for sec_id, sec in data.get("hierarchy", {}).items():
            if sec_id == "root":
                continue
                
            new_id = f"chunk{i}_{sec_id}"
            
            # Update page numbers
            if "page_start" in sec:
                sec["page_start"] = sec.get("page_start", 1) + page_offset
            if "page_end" in sec:
                sec["page_end"] = sec.get("page_end", 1) + page_offset
            
            merged["hierarchy"][new_id] = sec
            sec["section_id"] = new_id
            sec["parent_id"] = "root"  # Attach to master root
            all_section_ids.append(new_id)
        
        # Merge tables
        for table_id, table in data.get("tables", {}).items():
            new_id = f"chunk{i}_{table_id}"
            if "page_number" in table:
                table["page_number"] = table.get("page_number", 1) + page_offset
            merged["tables"][new_id] = table
            table["table_id"] = new_id
        
        # Merge images
        for img_id, img in data.get("images", {}).items():
            new_id = f"chunk{i}_{img_id}"
            if "page_number" in img:
                img["page_number"] = img.get("page_number", 1) + page_offset
            merged["images"][new_id] = img
            img["image_id"] = new_id
        
        # Merge spatial index
        for page_num, items in data.get("spatial_index", {}).items():
            adjusted_page = page_num + page_offset
            if adjusted_page not in merged["spatial_index"]:
                merged["spatial_index"][adjusted_page] = []
            
            for item in items:
                item_copy = item.copy()
                item_copy["element_id"] = f"chunk{i}_{item['element_id']}"
                merged["spatial_index"][adjusted_page].append(item_copy)
        
        # Update totals
        merged["document_info"]["total_elements"] += data.get("document_info", {}).get("total_elements", 0)
        merged["document_info"]["total_sections"] += data.get("document_info", {}).get("total_sections", 0)
        merged["document_info"]["total_tables"] += data.get("document_info", {}).get("total_tables", 0)
        merged["document_info"]["total_images"] += data.get("document_info", {}).get("total_images", 0)
        
        print(f"   Elements: {data.get('document_info', {}).get('total_elements', 0)}")
        print(f"   Sections: {data.get('document_info', {}).get('total_sections', 0)}")
    
    # Update root children
    merged["hierarchy"]["root"]["children"] = all_section_ids
    
    # Save merged JSON
    merged_path = output_dir / f"merged_complete_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(merged_path, 'w', encoding='utf-8') as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"[SUCCESS] Merged JSON saved to: {merged_path}")
    print(f"   Total elements: {merged['document_info']['total_elements']}")
    print(f"   Total sections: {merged['document_info']['total_sections']}")
    print(f"   Total tables: {merged['document_info']['total_tables']}")
    print(f"   Total images: {merged['document_info']['total_images']}")
    print(f"{'='*60}")
    
    return merged_path

def import_to_neo4j(json_path, keep_existing=False):
    """Import merged JSON to Neo4j"""
    
    cmd = [
        sys.executable, "import_to_neo4j.py",
        str(json_path)
    ]
    
    if keep_existing:
        cmd.append("--keep")
    
    print(f"\n{'='*60}")
    print(f"Importing to Neo4j: {json_path.name}")
    print(f"{'='*60}")
    
    success, output = run_command_with_retry(cmd, max_retries=2, delay=5)
    
    if success:
        print(f"[SUCCESS] Imported to Neo4j successfully")
        return True
    else:
        print(f"[FAILED] Import to Neo4j failed")
        return False

def main():
    # Configuration
    pdf_folder = Path("split_pdf")
    output_dir = Path("./output")
    output_dir.mkdir(exist_ok=True)
    
    # Get all PDF files sorted
    pdf_files = sorted(pdf_folder.glob("*.pdf"))
    
    if not pdf_files:
        print(f"[ERROR] No PDF files found in {pdf_folder}")
        print("Please place your split PDFs in the 'split_pdf' folder")
        return
    
    print(f"{'='*60}")
    print(f"Found {len(pdf_files)} PDF chunks to process")
    for i, pdf in enumerate(pdf_files, 1):
        print(f"  {i}. {pdf.name}")
    print(f"{'='*60}")
    
    # Process each PDF chunk
    successful_jsons = []
    
    for i, pdf_path in enumerate(pdf_files, 1):
        print(f"\n{'#'*60}")
        print(f"CHUNK {i}/{len(pdf_files)}")
        print(f"{'#'*60}")
        
        total_chunks = len(pdf_files)
        success, json_path = process_pdf_chunk(pdf_path, i, output_dir, total_chunks)
        
        if success and json_path:
            successful_jsons.append(json_path)
            print(f"[PROGRESS] Completed {len(successful_jsons)}/{len(pdf_files)} chunks")
        else:
            print(f"[WARNING] Chunk {i} failed, continuing with next chunk")
        
        # Wait between chunks to avoid rate limiting
        if i < len(pdf_files):
            print(f"\n[WAIT] Waiting 10 seconds before next chunk...")
            time.sleep(10)
    
    # Merge all successful JSON files
    if successful_jsons:
        print(f"\n{'='*60}")
        print(f"Successfully processed {len(successful_jsons)}/{len(pdf_files)} chunks")
        print(f"{'='*60}")
        
        merged_json = merge_json_files(successful_jsons, output_dir)
        
        if merged_json:
            # Import to Neo4j
            import_to_neo4j(merged_json, keep_existing=False)
            
            print(f"\n{'='*60}")
            print(f"[COMPLETE] All chunks processed and imported!")
            print(f"   Processed: {len(successful_jsons)} chunks")
            print(f"   Merged JSON: {merged_json}")
            print(f"{'='*60}")
        else:
            print("[ERROR] Failed to merge JSON files")
    else:
        print("[ERROR] No chunks were successfully processed")

if __name__ == "__main__":
    main()