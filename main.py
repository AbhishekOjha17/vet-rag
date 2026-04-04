"""
Production-grade PDF Extraction System for Merck Manual
Enhanced with spatial heading detection and colon partitioning
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import os
import json
import hashlib
import uuid
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from pathlib import Path
import asyncio
from dataclasses import dataclass, asdict
import re

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import requests
from dotenv import load_dotenv
import uvicorn

# Load environment variables
load_dotenv()

# ============================================================================
# Configuration Classes
# ============================================================================

@dataclass
class UnstructuredConfig:
    """Configuration for Unstructured.io API"""
    api_key: str = os.getenv("UNSTRUCTURED_API_KEY", "")
    api_url: str = os.getenv(
        "UNSTRUCTURED_API_URL",
        "https://api.unstructuredapp.io/general/v0/general"
    )
    strategy: str = os.getenv("UNSTRUCTURED_STRATEGY", "hi_res")
    extract_images: bool = os.getenv("EXTRACT_IMAGES", "true").lower() == "true"
    extract_tables: bool = os.getenv("EXTRACT_TABLES", "true").lower() == "true"
    coordinates: bool = True
    include_page_breaks: bool = True
    request_timeout: int = int(os.getenv("REQUEST_TIMEOUT", "1500"))  # Increased to 25 minutes


@dataclass
class OutputConfig:
    """Output configuration"""
    output_dir: str = os.getenv("OUTPUT_DIR", "./output")
    images_dir: str = os.getenv("IMAGES_DIR", "./output/images")
    tables_dir: str = os.getenv("TABLES_DIR", "./output/tables")

    def __post_init__(self):
        """Create output directories if they don't exist"""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.images_dir).mkdir(parents=True, exist_ok=True)
        Path(self.tables_dir).mkdir(parents=True, exist_ok=True)


# ============================================================================
# Data Models - Enhanced Version
# ============================================================================

class Element(BaseModel):
    """Individual element from Unstructured.io with full metadata"""
    element_id: str
    type: str
    text: str
    metadata: Dict[str, Any]
    spatial_coordinates: Optional[Dict[str, Any]] = None
    parent_id: Optional[str] = None
    children: List[str] = []
    
    # Table-specific fields
    table_html: Optional[str] = None
    
    # Image-specific fields
    image_path: Optional[str] = None
    image_caption: Optional[str] = None
    
    # Enhanced fields for spatial detection
    spatial_level: Optional[int] = None
    font_height: Optional[float] = None
    indent: Optional[float] = None


class Section(BaseModel):
    """Hierarchical section structure"""
    section_id: str
    section_type: str  # "heading", "definition", "document"
    title: str
    level: int
    page_start: int
    page_end: int
    parent_id: Optional[str]
    children: List[str] = []
    elements: List[str] = []
    section_path: str = ""
    definition_term: Optional[str] = None  # For colon-partitioned sections


class MasterJSON(BaseModel):
    """Complete master JSON structure"""
    document_info: Dict[str, Any]
    elements: Dict[str, Any]
    hierarchy: Dict[str, Any]
    tables: Dict[str, Dict[str, Any]]
    images: Dict[str, Dict[str, Any]]
    spatial_index: Dict[int, List[Dict[str, Any]]]
    metadata: Dict[str, Any]


# ============================================================================
# Unstructured.io API Processor
# ============================================================================

class UnstructuredProcessor:
    """Handles all interactions with Unstructured.io API"""

    def __init__(self, config: UnstructuredConfig):
        self.config = config
        self.headers = {
            "accept": "application/json",
            "unstructured-api-key": config.api_key,
        }

    async def process_pdf(self, file_content: bytes, start_page: int, end_page: int) -> List[Dict]:
        """Send PDF to Unstructured API and return structured elements"""
        files = {
            "files": ("document.pdf", file_content, "application/pdf"),
        }

        data = {
            "strategy": self.config.strategy,
            "pdf_infer_table_structure": "true",
            "coordinates": "true",
            "extract_images": str(self.config.extract_images).lower(),
            "extract_tables": str(self.config.extract_tables).lower(),
        }

        try:
            print(f"Processing PDF with Unstructured.io API...")
            print(f"URL: {self.config.api_url}")
            print(f"Pages: {start_page}-{end_page}")
            print(f"Timeout: {self.config.request_timeout}s")
            
            response = requests.post(
                self.config.api_url,
                headers=self.headers,
                files=files,
                data=data,
                timeout=self.config.request_timeout,
            )

            print(f"Status Code: {response.status_code}")

            if response.status_code != 200:
                raise Exception(f"Unstructured API error: {response.status_code} - {response.text}")

            result = response.json()
            
            if not isinstance(result, list):
                raise Exception(f"Unexpected response format: {type(result)}")

            # Filter by page range
            if start_page and end_page:
                filtered = []
                for element in result:
                    page_num = element.get("metadata", {}).get("page_number", 1)
                    if start_page <= page_num <= end_page:
                        filtered.append(element)
                return filtered

            return result

        except requests.exceptions.Timeout:
            raise Exception(f"Unstructured API request timed out after {self.config.request_timeout}s")
        except Exception as e:
            raise Exception(f"Failed to process PDF: {str(e)}")

    def parse_elements(self, unstructured_response: List[Dict]) -> Dict[str, Element]:
        """
        Parse Unstructured.io response into Element objects
        Enhanced with spatial metrics for heading detection
        """
        elements = {}
        
        for idx, element in enumerate(unstructured_response):
            element_type = element.get("type", "Unknown")
            metadata = element.get("metadata", {})
            
            # Extract coordinates if available
            coordinates = None
            font_height = None
            indent = None
            
            if "coordinates" in metadata and metadata["coordinates"]:
                coord_data = metadata["coordinates"]
                if isinstance(coord_data, dict) and "points" in coord_data:
                    points = coord_data["points"]
                    if len(points) >= 2:
                        x1, y1 = points[0][0], points[0][1]
                        x2, y2 = points[2][0], points[2][1]
                        
                        coordinates = {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "system": coord_data.get("system", "pixel")
                        }
                        
                        # Calculate font height from bounding box
                        font_height = y2 - y1
                        indent = x1
            
            # Generate element ID
            element_id = f"elem_{idx:04d}_{hashlib.md5(element.get('text', '').encode()).hexdigest()[:8]}"
            
            # Get parent ID if exists
            parent_id = metadata.get("parent_id")
            
            # Create Element object
            element_obj = Element(
                element_id=element_id,
                type=element_type,
                text=element.get("text", ""),
                metadata={
                    "page_number": metadata.get("page_number", 1),
                    "filename": metadata.get("filename"),
                    "is_extracted": metadata.get("is_extracted", "true"),
                    "languages": metadata.get("languages", []),
                    "filetype": metadata.get("filetype", "application/pdf"),
                    "element_index": idx,
                },
                spatial_coordinates=coordinates,
                parent_id=parent_id,
                children=[],
                font_height=font_height,
                indent=indent,
            )
            
            # Add table-specific data
            if element_type == "Table":
                element_obj.table_html = metadata.get("text_as_html", "")
                if not element_obj.table_html:
                    element_obj.table_html = f"<table><tr><td>{element.get('text', '')}</td></tr></table>"
            
            # Add image-specific data
            elif element_type == "Image":
                element_obj.image_path = metadata.get("image_path", "")
                element_obj.image_caption = element.get("text", "")
            
            elements[element_id] = element_obj
        
        # Build parent-child relationships
        for element_id, element in elements.items():
            if element.parent_id and element.parent_id in elements:
                elements[element.parent_id].children.append(element_id)
        
        return elements


# ============================================================================
# Enhanced Hierarchy Builder with Spatial Detection
# ============================================================================

class SpatialHeadingDetector:
    """Detects heading levels using spatial coordinates and font metrics"""
    
    def __init__(self):
        self.vertical_threshold = 20  # pixels
        self.indent_threshold = 20     # pixels
        self.min_font_height = 8       # pixels
    
    def is_likely_page_number(self, element: Element) -> bool:
        """Check if element is likely a page number header"""
        text = element.text.strip()
        
        # Pure numbers
        if text.isdigit():
            return True
        
        # Very short and numeric
        if len(text) <= 3 and text.replace('.', '').isdigit():
            return True
        
        # Page numbers often at top of page (y1 < 50)
        if element.spatial_coordinates and element.spatial_coordinates.get('y1', 1000) < 50:
            if text.isdigit() or (len(text) <= 3 and text.replace('-', '').isdigit()):
                return True
        
        return False
    
    def get_font_size_proxy(self, element: Element) -> float:
        """Get font size proxy from bounding box height"""
        if element.font_height and element.font_height > 0:
            return element.font_height
        return 0
    
    def assign_levels(self, elements: Dict[str, Element]) -> Dict[str, int]:
        """Assign heading levels using spatial information"""
        
        # Collect candidate headings (Title or Header, not page numbers)
        candidates = []
        for elem_id, elem in elements.items():
            if elem.type in ["Title", "Header"]:
                # Skip page numbers
                if self.is_likely_page_number(elem):
                    continue
                candidates.append((elem_id, elem))
        
        if not candidates:
            return {}
        
        # Group by page
        by_page: Dict[int, List[Tuple[str, Element]]] = {}
        for elem_id, elem in candidates:
            page_num = elem.metadata.get("page_number", 1)
            if page_num not in by_page:
                by_page[page_num] = []
            by_page[page_num].append((elem_id, elem))
        
        # Sort each page by y-position
        for page_num in by_page:
            by_page[page_num].sort(key=lambda x: x[1].spatial_coordinates.get('y1', 0) if x[1].spatial_coordinates else 0)
        
        # Assign levels per page
        level_map: Dict[str, int] = {}
        
        # Global tracking for cross-page consistency
        all_headings = []
        for page_num in sorted(by_page.keys()):
            for elem_id, elem in by_page[page_num]:
                all_headings.append((elem_id, elem, page_num))
        
        # First pass: assign relative levels within each page
        for page_num, headings in by_page.items():
            if not headings:
                continue
            
            prev_y = None
            prev_level = 1
            prev_indent = None
            
            for idx, (elem_id, elem) in enumerate(headings):
                coords = elem.spatial_coordinates
                if not coords:
                    level_map[elem_id] = 1
                    continue
                
                y_pos = coords.get('y1', 0)
                indent = coords.get('x1', 0)
                font_height = self.get_font_size_proxy(elem)
                
                # First heading on page
                if idx == 0:
                    # Check if this continues from previous page
                    if page_num > 1 and page_num-1 in by_page and by_page[page_num-1]:
                        last_elem_id, last_elem = by_page[page_num-1][-1]
                        if last_elem_id in level_map:
                            last_level = level_map[last_elem_id]
                            # If y-position is similar to previous page's last heading, keep same level
                            if abs(y_pos - (last_elem.spatial_coordinates.get('y1', 0) if last_elem.spatial_coordinates else 0)) < self.vertical_threshold:
                                level_map[elem_id] = last_level
                                prev_level = last_level
                                prev_y = y_pos
                                prev_indent = indent
                                continue
                    
                    level_map[elem_id] = 1
                    prev_level = 1
                else:
                    # Compare with previous heading on same page
                    delta_y = y_pos - prev_y if prev_y else 0
                    delta_indent = indent - prev_indent if prev_indent else 0
                    
                    # Determine level
                    if abs(delta_y) < self.vertical_threshold:
                        # Same vertical position -> same level
                        level_map[elem_id] = prev_level
                    elif delta_y > self.vertical_threshold:
                        # Lower on page -> child level
                        level_map[elem_id] = prev_level + 1
                    else:
                        # Higher on page -> parent level
                        level_map[elem_id] = max(1, prev_level - 1)
                    
                    # Adjust for indentation
                    if delta_indent > self.indent_threshold:
                        level_map[elem_id] = prev_level + 1
                    elif delta_indent < -self.indent_threshold:
                        level_map[elem_id] = max(1, prev_level - 1)
                
                # Adjust for font size (larger font = higher level)
                if idx > 0 and font_height > 0:
                    prev_font = self.get_font_size_proxy(headings[idx-1][1])
                    if prev_font > 0:
                        if font_height < prev_font - 2:  # Smaller font -> child
                            level_map[elem_id] = prev_level + 1
                        elif font_height > prev_font + 2:  # Larger font -> parent
                            level_map[elem_id] = max(1, prev_level - 1)
                
                prev_level = level_map[elem_id]
                prev_y = y_pos
                prev_indent = indent
        
        # Second pass: normalize levels across document
        if level_map:
            max_level = max(level_map.values())
            min_level = min(level_map.values())
            
            # Normalize to start from 1
            if min_level > 1:
                for elem_id in level_map:
                    level_map[elem_id] = level_map[elem_id] - min_level + 1
        
        # Store levels in elements
        for elem_id, level in level_map.items():
            if elem_id in elements:
                elements[elem_id].spatial_level = level
        
        return level_map


class HierarchyBuilder:
    """Builds hierarchical structure using spatial heading detection"""
    
    def __init__(self):
        self.spatial_detector = SpatialHeadingDetector()
    
    def build_hierarchy(self, elements: Dict[str, Element]) -> Dict[str, Section]:
        """Build hierarchy using spatial heading levels"""
        
        # First, assign spatial levels to headings
        heading_levels = self.spatial_detector.assign_levels(elements)
        
        sections = {}
        section_stack = []
        
        # Create root section
        root_id = "root"
        sections[root_id] = Section(
            section_id=root_id,
            section_type="document",
            title="Merck Manual - Circulatory System",
            level=0,
            page_start=1,
            page_end=1,
            parent_id=None,
            children=[],
            elements=[],
            section_path=""
        )
        section_stack.append((root_id, 0))
        
        current_section_id = root_id
        
        # Sort elements by page number and position
        sorted_elements = sorted(
            elements.values(),
            key=lambda e: (e.metadata.get("page_number", 1), 
                          e.spatial_coordinates.get('y1', 0) if e.spatial_coordinates else 0)
        )
        
        # Track last section for context carryover
        last_section_id = root_id
        last_section_level = 0
        
        for element in sorted_elements:
            page_num = element.metadata.get("page_number", 1)
            
            # Update root page range
            sections[root_id].page_end = max(sections[root_id].page_end, page_num)
            
            # Check if this is a heading
            heading_level = heading_levels.get(element.element_id)
            
            if heading_level is not None and element.type in ["Title", "Header"]:
                # Found a heading
                
                # Pop stack to appropriate level
                while section_stack and section_stack[-1][1] >= heading_level:
                    section_stack.pop()
                
                parent_id = section_stack[-1][0] if section_stack else root_id
                
                # Context carryover: if this heading is same level as last section and on new page
                if (parent_id == root_id and last_section_id != root_id and 
                    heading_level == last_section_level and 
                    sections[last_section_id].page_end < page_num):
                    # Attach to previous section instead of root
                    parent_id = last_section_id
                
                # Create new section
                section_id = f"sec_{uuid.uuid4().hex[:8]}"
                new_section = Section(
                    section_id=section_id,
                    section_type="heading",
                    title=element.text.strip(),
                    level=heading_level,
                    page_start=page_num,
                    page_end=page_num,
                    parent_id=parent_id,
                    children=[],
                    elements=[element.element_id],
                    section_path=""
                )
                
                sections[section_id] = new_section
                sections[parent_id].children.append(section_id)
                section_stack.append((section_id, heading_level))
                current_section_id = section_id
                last_section_id = section_id
                last_section_level = heading_level
            else:
                # Add non-heading element to current section
                if current_section_id and current_section_id in sections:
                    sections[current_section_id].elements.append(element.element_id)
                    sections[current_section_id].page_end = max(
                        sections[current_section_id].page_end, page_num
                    )
                else:
                    sections[root_id].elements.append(element.element_id)
            
            # Update all active sections' page_end
            for sid, _ in section_stack:
                if sid in sections:
                    sections[sid].page_end = max(sections[sid].page_end, page_num)
        
        # Build section paths
        for section_id, section in sections.items():
            if section_id != "root":
                section.section_path = self.get_section_path(sections, section_id)
        
        return sections
    
    def get_section_path(self, sections: Dict[str, Section], section_id: str) -> str:
        """Build full section path"""
        path_parts = []
        current = section_id
        
        while current != "root" and current in sections:
            section = sections[current]
            path_parts.insert(0, section.title)
            current = section.parent_id
        
        return " > ".join(path_parts)


# ============================================================================
# Colon Partitioner
# ============================================================================

class ColonPartitioner:
    """Detects colon-separated definitions and creates subsections"""
    
    def __init__(self):
        self.colon_pattern = re.compile(r'^([A-Za-z\s]+):\s+', re.MULTILINE)
    
    def partition_colon_definitions(self, hierarchy: Dict[str, Section], 
                                    elements: Dict[str, Element]) -> Dict[str, Section]:
        """Create definition sections for colon-separated terms"""
        
        # We need to traverse sections and find colon elements
        new_sections = {}
        
        # Process each section (excluding root)
        for section_id, section in list(hierarchy.items()):
            if section_id == "root" or section.section_type != "heading":
                continue
            
            elements_to_process = section.elements.copy()
            new_elements_list = []
            current_definition = None
            
            for elem_id in elements_to_process:
                element = elements.get(elem_id)
                if not element or element.type != "NarrativeText":
                    if current_definition:
                        current_definition.elements.append(elem_id)
                    else:
                        new_elements_list.append(elem_id)
                    continue
                
                # Check for colon pattern at start
                match = self.colon_pattern.match(element.text.strip())
                if match:
                    # Found a definition term
                    term = match.group(1).strip()
                    
                    # If we were building a definition, close it
                    if current_definition:
                        new_sections[current_definition.section_id] = current_definition
                    
                    # Create new definition section
                    def_id = f"def_{uuid.uuid4().hex[:8]}"
                    current_definition = Section(
                        section_id=def_id,
                        section_type="definition",
                        title=term,
                        level=section.level + 1,
                        page_start=element.metadata.get("page_number", 1),
                        page_end=element.metadata.get("page_number", 1),
                        parent_id=section_id,
                        children=[],
                        elements=[elem_id],
                        section_path="",
                        definition_term=term
                    )
                    
                    # Add to section's children
                    if def_id not in section.children:
                        section.children.append(def_id)
                else:
                    # Regular text
                    if current_definition:
                        # Add to current definition
                        current_definition.elements.append(elem_id)
                        current_definition.page_end = max(
                            current_definition.page_end,
                            element.metadata.get("page_number", 1)
                        )
                    else:
                        new_elements_list.append(elem_id)
            
            # Close last definition if exists
            if current_definition:
                new_sections[current_definition.section_id] = current_definition
            
            # Update section's elements (only those not in definitions)
            section.elements = new_elements_list
        
        # Merge new sections into hierarchy
        for def_id, def_section in new_sections.items():
            hierarchy[def_id] = def_section
        
        return hierarchy


# ============================================================================
# Table and Image Extractor
# ============================================================================

class TableImageExtractor:
    """Extracts and stores tables and images separately"""
    
    def __init__(self, output_config: OutputConfig):
        self.output_config = output_config
    
    def extract_tables(self, elements: Dict[str, Element]) -> Dict[str, Dict[str, Any]]:
        """Extract tables from elements"""
        tables = {}
        
        for element_id, element in elements.items():
            if element.type == "Table" and element.table_html:
                table_id = f"table_{uuid.uuid4().hex[:8]}"
                page_num = element.metadata.get("page_number", 1)
                
                # Extract caption if present
                caption = ""
                text_lines = element.text.split('\n')
                if text_lines and len(text_lines) > 1:
                    potential_caption = text_lines[0]
                    if len(potential_caption) < 100 and (
                        'table' in potential_caption.lower() or 'fig' in potential_caption.lower()
                    ):
                        caption = potential_caption
                
                tables[table_id] = {
                    "table_id": table_id,
                    "html": element.table_html,
                    "text": element.text,
                    "caption": caption,
                    "page_number": page_num,
                    "element_id": element_id,
                    "spatial_coordinates": element.spatial_coordinates,
                }
                
                # Save table HTML to file
                table_path = Path(self.output_config.tables_dir) / f"{table_id}.html"
                with open(table_path, 'w', encoding='utf-8') as f:
                    f.write(f"<html><body><h3>Table {table_id}</h3>{element.table_html}</body></html>")
                
                tables[table_id]["file_path"] = str(table_path)
        
        return tables
    
    def extract_images(self, elements: Dict[str, Element]) -> Dict[str, Dict[str, Any]]:
        """Extract images from elements"""
        images = {}
        
        for element_id, element in elements.items():
            if element.type == "Image":
                image_id = f"img_{uuid.uuid4().hex[:8]}"
                page_num = element.metadata.get("page_number", 1)
                
                images[image_id] = {
                    "image_id": image_id,
                    "image_path": element.image_path or "",
                    "caption": element.image_caption or "",
                    "page_number": page_num,
                    "element_id": element_id,
                    "text": element.text,
                    "spatial_coordinates": element.spatial_coordinates,
                }
        
        return images


# ============================================================================
# Main Extraction Service
# ============================================================================

class MerckManualExtractor:
    """Main service for extracting and processing Merck Manual content"""
    
    def __init__(self, pages_per_chunk: int = 30):
        self.unstructured_config = UnstructuredConfig()
        self.output_config = OutputConfig()
        self.unstructured_processor = UnstructuredProcessor(self.unstructured_config)
        self.hierarchy_builder = HierarchyBuilder()
        self.colon_partitioner = ColonPartitioner()
        self.table_image_extractor = TableImageExtractor(self.output_config)
        self.pages_per_chunk = pages_per_chunk
    
    async def extract(self, file_content: bytes, start_page: int, end_page: int, 
                     include_embeddings_placeholder: bool = True) -> MasterJSON:
        """Main extraction method with optional page splitting"""
        
        total_pages = end_page - start_page + 1
        
        # If document is large, split into chunks
        if total_pages > self.pages_per_chunk:
            print(f"[WARNING] Large document ({total_pages} pages). Splitting into chunks of {self.pages_per_chunk} pages...")
            all_elements = []
            
            for chunk_start in range(start_page, end_page + 1, self.pages_per_chunk):
                chunk_end = min(chunk_start + self.pages_per_chunk - 1, end_page)
                print(f"\n Processing chunk: pages {chunk_start}-{chunk_end}")
                
                chunk_response = await self.unstructured_processor.process_pdf(
                    file_content, chunk_start, chunk_end
                )
                all_elements.extend(chunk_response)
                
                print(f"   Extracted {len(chunk_response)} elements from this chunk")
            
            unstructured_response = all_elements
            print(f"\n Total elements across all chunks: {len(unstructured_response)}")
        else:
            # Process normally
            unstructured_response = await self.unstructured_processor.process_pdf(
                file_content, start_page, end_page
            )
        
        # Parse into Element objects
        elements = self.unstructured_processor.parse_elements(unstructured_response)
        
        # Build hierarchy with spatial detection
        hierarchy = self.hierarchy_builder.build_hierarchy(elements)
        
        # Apply colon partitioning
        hierarchy = self.colon_partitioner.partition_colon_definitions(hierarchy, elements)
        
        # Extract tables and images
        tables = self.table_image_extractor.extract_tables(elements)
        images = self.table_image_extractor.extract_images(elements)
        
        # Build spatial index
        spatial_index = {}
        for element_id, element in elements.items():
            page_num = element.metadata.get("page_number", 1)
            if page_num not in spatial_index:
                spatial_index[page_num] = []
            
            spatial_index[page_num].append({
                "element_id": element_id,
                "type": element.type,
                "text": element.text[:200] if element.text else "",
                "coordinates": element.spatial_coordinates,
                "parent_id": element.parent_id,
                "spatial_level": element.spatial_level,
            })
        
        # Add embeddings placeholder
        if include_embeddings_placeholder:
            for element in elements.values():
                element.metadata["embeddings_placeholder"] = {
                    "embedding_model": "to_be_implemented",
                    "embedding_vector": None,
                    "embedding_timestamp": None,
                    "notes": "Placeholder for future embedding generation"
                }
        
        # Build master JSON
        master_json = MasterJSON(
            document_info={
                "title": "Merck Manual - Circulatory System",
                "pages": f"{start_page}-{end_page}",
                "total_elements": len(elements),
                "total_sections": len(hierarchy),
                "total_tables": len(tables),
                "total_images": len(images),
                "extraction_strategy": self.unstructured_config.strategy,
                "spatial_detection_enabled": True,
                "colon_partitioning_enabled": True,
            },
            elements={eid: element.model_dump() for eid, element in elements.items()},
            hierarchy={sid: section.model_dump() for sid, section in hierarchy.items()},
            tables=tables,
            images=images,
            spatial_index={page: items for page, items in spatial_index.items()},
            metadata={
                "extraction_date": datetime.now().isoformat(),
                "unstructured_config": asdict(self.unstructured_config),
                "output_config": asdict(self.output_config),
                "embeddings_placeholder_included": include_embeddings_placeholder,
                "pages_per_chunk": self.pages_per_chunk,
                "features": [
                    "Spatial heading detection with font metrics",
                    "Colon-separated definition partitioning",
                    "Context carryover between pages",
                    "Page number filtering"
                ],
            }
        )
        
        # Save to file
        output_file = Path(self.output_config.output_dir) / f"merck_manual_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(master_json.model_dump(), f, indent=2, ensure_ascii=False)
        
        print(f"\n Extraction complete!")
        print(f"   Output saved to: {output_file}")
        print(f"   Total elements: {len(elements)}")
        print(f"   Total sections: {len(hierarchy)}")
        print(f"   - Heading sections: {sum(1 for s in hierarchy.values() if s.section_type == 'heading')}")
        print(f"   - Definition sections: {sum(1 for s in hierarchy.values() if s.section_type == 'definition')}")
        print(f"   Total tables: {len(tables)}")
        print(f"   Total images: {len(images)}")
        print(f"   Pages: {start_page}-{end_page}")
        
        return master_json


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Merck Manual PDF Extraction System",
    description="Enhanced PDF extraction with spatial detection and colon partitioning",
    version="3.0.0",
)


@app.get("/")
async def root():
    return {
        "service": "Merck Manual PDF Extraction System",
        "version": "3.0.0",
        "status": "running",
        "features": [
            "Spatial heading detection (y-position, indentation, font size)",
            "Colon-separated definition partitioning",
            "Context carryover between pages",
            "Page number filtering",
            "Preserves original document structure",
            "Extracts spatial coordinates for all elements",
            "Separate table and image extraction",
            "RAG-ready output format"
        ],
        "endpoints": {
            "POST /extract": "Extract content from PDF",
            "GET /health": "Health check",
        },
    }


@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/extract")
async def extract(
    file: UploadFile = File(..., description="PDF file to extract"),
    start_page: int = Form(42, ge=1, description="Starting page number"),
    end_page: int = Form(187, ge=1, description="Ending page number"),
    pages_per_chunk: int = Form(30, ge=10, le=100, description="Pages to process per chunk (auto-splitting for large docs)"),
    include_embeddings_placeholder: bool = Form(True, description="Include embeddings placeholder"),
):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    if start_page > end_page:
        raise HTTPException(status_code=400, detail="Start page must be less than or equal to end page")
    
    try:
        file_content = await file.read()
        extractor = MerckManualExtractor(pages_per_chunk=pages_per_chunk)
        result = await extractor.extract(
            file_content=file_content,
            start_page=start_page,
            end_page=end_page,
            include_embeddings_placeholder=include_embeddings_placeholder,
        )
        return JSONResponse(status_code=200, content=result.dict())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")


# ============================================================================
# CLI Entry Point
# ============================================================================

async def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract content from Merck Manual PDF")
    parser.add_argument("pdf_path", help="Path to PDF file")
    parser.add_argument("--start-page", type=int, default=42, help="Starting page number")
    parser.add_argument("--end-page", type=int, default=187, help="Ending page number")
    parser.add_argument("--pages-per-chunk", type=int, default=30, help="Pages to process per chunk (auto-split large docs)")
    parser.add_argument("--no-embeddings-placeholder", action="store_true", help="Don't include embeddings placeholder")
    parser.add_argument("--serve", action="store_true", help="Run as API server")
    
    args = parser.parse_args()
    
    if args.serve:
        uvicorn.run(
            app,
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("DEBUG_MODE", "false").lower() == "true",
            timeout_keep_alive=600,  # Increased for long-running requests
        )
    else:
        with open(args.pdf_path, 'rb') as f:
            file_content = f.read()
        
        extractor = MerckManualExtractor(pages_per_chunk=args.pages_per_chunk)
        result = await extractor.extract(
            file_content=file_content,
            start_page=args.start_page,
            end_page=args.end_page,
            include_embeddings_placeholder=not args.no_embeddings_placeholder,
        )
        
        print("\n Extraction Summary:")
        print(f"   Total elements: {len(result.elements)}")
        print(f"   Total sections: {len(result.hierarchy)}")
        print(f"   Total tables: {len(result.tables)}")
        print(f"   Total images: {len(result.images)}")
        
        # Show heading structure sample
        print("\n Section hierarchy sample:")
        heading_sections = [(sid, s) for sid, s in result.hierarchy.items() if s.get('section_type') == 'heading']
        for i, (sid, section) in enumerate(list(heading_sections)[:10]):
            indent = "  " * section.get('level', 0)
            print(f"{indent}• {section['title']} (level {section.get('level')})")


if __name__ == "__main__":
    asyncio.run(main())