"""
Extract images from PDF using coordinates from the JSON output
Updated to work with the element-based structure
"""

import json
import fitz  # PyMuPDF
from pathlib import Path
import sys


def extract_images_from_pdf(json_path, pdf_path, output_dir="./output/extracted_images"):
    """
    Extract images from PDF using coordinates stored in JSON
    
    Args:
        json_path: Path to the master JSON file
        pdf_path: Path to the original PDF
        output_dir: Directory to save extracted images
    """
    
    # Load JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open PDF
    doc = fitz.open(pdf_path)
    
    extracted_count = 0
    updated = False
    
    # Extract images from elements (type = "Image")
    elements = data.get('elements', {})
    images_dict = data.get('images', {})
    
    for element_id, element in elements.items():
        if element.get('type') != 'Image':
            continue
        
        page_num = element.get('metadata', {}).get('page_number')
        coordinates = element.get('spatial_coordinates')
        
        if not coordinates or not page_num:
            print(f"⚠️  Skipping {element_id}: No coordinates or page number")
            continue
        
        try:
            # Get page
            page = doc[page_num - 1]  # PyMuPDF uses 0-indexed pages
            
            # Get coordinates
            x1 = coordinates.get('x1', 0)
            y1 = coordinates.get('y1', 0)
            x2 = coordinates.get('x2', 0)
            y2 = coordinates.get('y2', 0)
            
            # Create rectangle for cropping
            rect = fitz.Rect(x1, y1, x2, y2)
            
            # Get pixmap of the area
            pix = page.get_pixmap(clip=rect, matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality
            
            # Find corresponding image entry
            image_id = None
            for img_id, img_data in images_dict.items():
                if img_data.get('element_id') == element_id:
                    image_id = img_id
                    break
            
            # If no match found, create a new image entry
            if not image_id:
                image_id = f"img_{element_id.split('_')[1] if len(element_id.split('_')) > 1 else element_id[:8]}"
                images_dict[image_id] = {
                    "image_id": image_id,
                    "element_id": element_id,
                    "page_number": page_num,
                    "spatial_coordinates": coordinates,
                    "caption": element.get('text', ''),
                    "image_path": element.get('image_path', '')
                }
            
            # Save image
            img_filename = f"{image_id}.png"
            img_path = output_path / img_filename
            pix.save(str(img_path))
            
            # Update JSON with actual image path
            images_dict[image_id]['extracted_image_path'] = str(img_path)
            element['extracted_image_path'] = str(img_path)
            
            extracted_count += 1
            print(f"✅ Extracted {image_id} from page {page_num} -> {img_path}")
            updated = True
            
        except Exception as e:
            print(f"❌ Failed to extract image from {element_id}: {e}")
    
    # Also check images dictionary directly
    for image_id, image_data in images_dict.items():
        if 'extracted_image_path' in image_data:
            continue  # Already extracted
            
        page_num = image_data.get('page_number')
        coordinates = image_data.get('spatial_coordinates')
        element_id = image_data.get('element_id')
        
        if not coordinates or not page_num:
            continue
        
        try:
            # Get page
            page = doc[page_num - 1]
            
            # Get coordinates
            x1 = coordinates.get('x1', 0)
            y1 = coordinates.get('y1', 0)
            x2 = coordinates.get('x2', 0)
            y2 = coordinates.get('y2', 0)
            
            # Create rectangle for cropping
            rect = fitz.Rect(x1, y1, x2, y2)
            
            # Get pixmap of the area
            pix = page.get_pixmap(clip=rect, matrix=fitz.Matrix(2, 2))
            
            # Save image
            img_filename = f"{image_id}.png"
            img_path = output_path / img_filename
            pix.save(str(img_path))
            
            # Update JSON
            images_dict[image_id]['extracted_image_path'] = str(img_path)
            
            # Also update corresponding element if exists
            if element_id and element_id in elements:
                elements[element_id]['extracted_image_path'] = str(img_path)
            
            extracted_count += 1
            print(f"✅ Extracted {image_id} from page {page_num} -> {img_path}")
            updated = True
            
        except Exception as e:
            print(f"❌ Failed to extract {image_id}: {e}")
    
    # Save updated JSON if any changes were made
    if updated:
        updated_json_path = json_path.replace('.json', '_with_images.json')
        with open(updated_json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"\n📝 Updated JSON saved to: {updated_json_path}")
    
    print(f"\n🎉 Extraction complete!")
    print(f"   Extracted {extracted_count} images")
    print(f"   Saved to: {output_dir}")
    
    doc.close()
    return extracted_count


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python extract_images.py <json_file> <pdf_file> [output_dir]")
        sys.exit(1)
    
    json_file = sys.argv[1]
    pdf_file = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else "./extracted_images"
    
    extract_images_from_pdf(json_file, pdf_file, output_dir)