# memgraph_import_elements_first.py
import json
import sys
from typing import Any, Dict, List, Optional, Tuple
from gqlalchemy import Memgraph
import os
import dotenv
dotenv.load_dotenv()
# ============================================
# MEMGRAPH CLOUD CONFIGURATION
# ============================================
# IMPORTANT:
# For gqlalchemy, use the raw host/IP only.
# Do NOT use "bolt+ssc://..." here.
MEMGRAPH_HOST = os.getenv("MEMGRAPH_HOST")
MEMGRAPH_PORT = int(os.getenv("MEMGRAPH_PORT"))
MEMGRAPH_USERNAME = os.getenv("MEMGRAPH_USERNAME")
MEMGRAPH_PASSWORD = os.getenv("MEMGRAPH_PASSWORD")

TEXT_LIMIT = 10000
HTML_LIMIT = 20000


def safe_text(value: Any, limit: int = TEXT_LIMIT) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    return text[:limit]


def run_query(connection: Memgraph, query: str, params: Optional[Dict[str, Any]] = None):
    connection.execute(query, params or {})


def get_page_count_from_range(pages_value: Any) -> int:
    """Supports values like: '1-10', '42-187', single int/string"""
    if pages_value is None:
        return 0

    if isinstance(pages_value, int):
        return pages_value

    s = str(pages_value).strip()
    if "-" in s:
        left, right = s.split("-", 1)
        try:
            start = int(left.strip())
            end = int(right.strip())
            return max(0, end - start + 1)
        except ValueError:
            return 0

    try:
        return int(s)
    except ValueError:
        return 0


def normalize_hierarchy(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Handles both possible hierarchy layouts"""
    hierarchy = data.get("hierarchy", {}) or {}
    normalized: Dict[str, Dict[str, Any]] = {}

    def visit(node_key: str, node: Dict[str, Any]):
        if not isinstance(node, dict):
            return

        section_id = node.get("section_id") or node_key
        node = dict(node)
        node["section_id"] = section_id
        normalized[section_id] = node

        children = node.get("children", [])
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict):
                    child_id = child.get("section_id")
                    if child_id:
                        child = dict(child)
                        if "parent_id" not in child:
                            child["parent_id"] = section_id
                        visit(child_id, child)

    for key, value in hierarchy.items():
        if isinstance(value, dict):
            visit(key, value)

    return normalized


def collect_pages(data: Dict[str, Any]) -> List[int]:
    pages = set()

    elements = data.get("elements", {}) or {}
    for elem in elements.values():
        page = elem.get("metadata", {}).get("page_number")
        if isinstance(page, int):
            pages.add(page)

    tables = data.get("tables", {}) or {}
    for table in tables.values():
        page = table.get("page_number")
        if isinstance(page, int):
            pages.add(page)

    images = data.get("images", {}) or {}
    for image in images.values():
        page = image.get("page_number")
        if isinstance(page, int):
            pages.add(page)

    if not pages:
        total = get_page_count_from_range(data.get("document_info", {}).get("pages"))
        if total > 0:
            return list(range(1, total + 1))

    return sorted(pages)


def create_constraints(connection: Memgraph):
    """
    Memgraph uniqueness constraints.
    If a constraint already exists, Memgraph may throw an error; we just note it.
    """
    constraints = [
        "CREATE CONSTRAINT ON (d:Document) ASSERT d.doc_id IS UNIQUE",
        "CREATE CONSTRAINT ON (p:Page) ASSERT p.page_key IS UNIQUE",
        "CREATE CONSTRAINT ON (s:Section) ASSERT s.section_id IS UNIQUE",
        "CREATE CONSTRAINT ON (e:Element) ASSERT e.element_id IS UNIQUE",
        "CREATE CONSTRAINT ON (t:Table) ASSERT t.table_id IS UNIQUE",
        "CREATE CONSTRAINT ON (i:Image) ASSERT i.image_id IS UNIQUE",
    ]

    for constraint in constraints:
        try:
            run_query(connection, constraint)
        except Exception as e:
            print(f"Note: {e}")


def create_document(connection: Memgraph, doc_id: str, data: Dict[str, Any]):
    doc_info = data.get("document_info", {}) or {}
    metadata = data.get("metadata", {}) or {}

    query = """
        MERGE (d:Document {doc_id: $doc_id})
        SET d.title = $title,
            d.pages = $pages,
            d.total_elements = $total_elements,
            d.total_sections = $total_sections,
            d.total_tables = $total_tables,
            d.total_images = $total_images,
            d.extraction_strategy = $extraction_strategy,
            d.extraction_date = $extraction_date
    """

    run_query(connection, query, {
        "doc_id": doc_id,
        "title": doc_info.get("title"),
        "pages": str(doc_info.get("pages")) if doc_info.get("pages") is not None else None,
        "total_elements": doc_info.get("total_elements"),
        "total_sections": doc_info.get("total_sections"),
        "total_tables": doc_info.get("total_tables"),
        "total_images": doc_info.get("total_images"),
        "extraction_strategy": doc_info.get("extraction_strategy"),
        "extraction_date": metadata.get("extraction_date"),
    })


def create_pages(connection: Memgraph, doc_id: str, pages: List[int]):
    for page_num in pages:
        query = """
            MATCH (d:Document {doc_id: $doc_id})
            MERGE (p:Page {page_key: $page_key})
            SET p.page_number = $page_number
            MERGE (d)-[:HAS_PAGE]->(p)
        """
        run_query(connection, query, {
            "doc_id": doc_id,
            "page_key": f"{doc_id}::page::{page_num}",
            "page_number": page_num,
        })

    for i in range(len(pages) - 1):
        p1 = pages[i]
        p2 = pages[i + 1]
        query = """
            MATCH (a:Page {page_key: $page_a})
            MATCH (b:Page {page_key: $page_b})
            MERGE (a)-[:NEXT_PAGE]->(b)
        """
        run_query(connection, query, {
            "page_a": f"{doc_id}::page::{p1}",
            "page_b": f"{doc_id}::page::{p2}",
        })


def create_sections(connection: Memgraph, doc_id: str, sections: Dict[str, Dict[str, Any]]):
    for section_id, sec in sections.items():
        query = """
            MERGE (s:Section {section_id: $section_id})
            SET s.title = $title,
                s.section_type = $section_type,
                s.level = $level,
                s.elements = $elements,
                s.page_start = $page_start,
                s.page_end = $page_end,
                s.section_path = $section_path,
                s.definition_term = $definition_term
        """
        run_query(connection, query, {
            "section_id": section_id,
            "title": sec.get("title"),
            "section_type": sec.get("section_type"),
            "level": sec.get("level"),
            "elements": sec.get("elements", []),
            "page_start": sec.get("page_start"),
            "page_end": sec.get("page_end"),
            "section_path": sec.get("section_path"),
            "definition_term": sec.get("definition_term"),
        })

        page_start = sec.get("page_start")
        if isinstance(page_start, int):
            query = """
                MATCH (s:Section {section_id: $section_id})
                MATCH (p:Page {page_key: $page_key})
                MERGE (p)-[:HAS_SECTION]->(s)
            """
            run_query(connection, query, {
                "section_id": section_id,
                "page_key": f"{doc_id}::page::{page_start}",
            })

    for section_id, sec in sections.items():
        parent_id = sec.get("parent_id")
        if parent_id:
            query = """
                MATCH (parent:Section {section_id: $parent_id})
                MATCH (child:Section {section_id: $child_id})
                MERGE (parent)-[:HAS_SUBSECTION]->(child)
            """
            run_query(connection, query, {
                "parent_id": parent_id,
                "child_id": section_id,
            })
        else:
            query = """
                MATCH (d:Document {doc_id: $doc_id})
                MATCH (s:Section {section_id: $section_id})
                MERGE (d)-[:HAS_SECTION]->(s)
            """
            run_query(connection, query, {
                "doc_id": doc_id,
                "section_id": section_id,
            })

    for section_id, sec in sections.items():
        children = sec.get("children", [])
        if isinstance(children, list):
            for child in children:
                child_id = None
                if isinstance(child, str):
                    child_id = child
                elif isinstance(child, dict):
                    child_id = child.get("section_id")

                if child_id and child_id in sections:
                    query = """
                        MATCH (parent:Section {section_id: $parent_id})
                        MATCH (child:Section {section_id: $child_id})
                        MERGE (parent)-[:HAS_SUBSECTION]->(child)
                    """
                    run_query(connection, query, {
                        "parent_id": section_id,
                        "child_id": child_id,
                    })


def create_elements(connection: Memgraph, doc_id: str, elements: Dict[str, Dict[str, Any]]):
    for element_id, elem in elements.items():
        meta = elem.get("metadata", {}) or {}
        coords = elem.get("spatial_coordinates", {}) or {}
        page_number = meta.get("page_number")
        element_index = meta.get("element_index")

        query = """
            MERGE (e:Element {element_id: $element_id})
            SET e.type = $type,
                e.text = $text,
                e.page_number = $page_number,
                e.filename = $filename,
                e.filetype = $filetype,
                e.languages = $languages,
                e.is_extracted = $is_extracted,
                e.element_index = $element_index,
                e.spatial_level = $spatial_level,
                e.x1 = $x1,
                e.y1 = $y1,
                e.x2 = $x2,
                e.y2 = $y2,
                e.coord_system = $coord_system,
                e.font_height = $font_height,
                e.indent = $indent,
                e.image_path = $image_path
        """
        run_query(connection, query, {
            "element_id": element_id,
            "type": elem.get("type"),
            "text": safe_text(elem.get("text")),
            "page_number": page_number,
            "filename": meta.get("filename"),
            "filetype": meta.get("filetype"),
            "languages": meta.get("languages"),
            "is_extracted": meta.get("is_extracted"),
            "element_index": element_index,
            "spatial_level": elem.get("spatial_level"),
            "x1": coords.get("x1"),
            "y1": coords.get("y1"),
            "x2": coords.get("x2"),
            "y2": coords.get("y2"),
            "coord_system": coords.get("system"),
            "font_height": elem.get("font_height"),
            "indent": elem.get("indent"),
            "image_path": elem.get("image_path"),
        })

        if isinstance(page_number, int):
            query = """
                MATCH (p:Page {page_key: $page_key})
                MATCH (e:Element {element_id: $element_id})
                MERGE (p)-[:HAS_ELEMENT]->(e)
            """
            run_query(connection, query, {
                "page_key": f"{doc_id}::page::{page_number}",
                "element_id": element_id,
            })


def link_elements_to_parents(connection: Memgraph, sections: Dict[str, Dict[str, Any]], elements: Dict[str, Dict[str, Any]]):
    element_ids = set(elements.keys())

    for section_id, sec in sections.items():
        sec_elements = sec.get("elements", [])
        if isinstance(sec_elements, list):
            for elem_id in sec_elements:
                if elem_id in element_ids:
                    query = """
                        MATCH (s:Section {section_id: $section_id})
                        MATCH (e:Element {element_id: $element_id})
                        MERGE (s)-[:CONTAINS_ELEMENT]->(e)
                    """
                    run_query(connection, query, {
                        "section_id": section_id,
                        "element_id": elem_id,
                    })

    for element_id, elem in elements.items():
        parent_id = elem.get("parent_id")
        if parent_id and parent_id in element_ids:
            query = """
                MATCH (parent:Element {element_id: $parent_id})
                MATCH (child:Element {element_id: $child_id})
                MERGE (parent)-[:HAS_CHILD]->(child)
            """
            run_query(connection, query, {
                "parent_id": parent_id,
                "child_id": element_id,
            })


def preserve_reading_order(connection: Memgraph, elements: Dict[str, Dict[str, Any]]):
    by_page: Dict[int, List[Tuple[int, str]]] = {}

    for element_id, elem in elements.items():
        meta = elem.get("metadata", {}) or {}
        page = meta.get("page_number")
        idx = meta.get("element_index")
        if isinstance(page, int) and isinstance(idx, int):
            by_page.setdefault(page, []).append((idx, element_id))

    for page, arr in by_page.items():
        arr.sort(key=lambda x: x[0])
        for i in range(len(arr) - 1):
            _, left_id = arr[i]
            _, right_id = arr[i + 1]
            query = """
                MATCH (a:Element {element_id: $a})
                MATCH (b:Element {element_id: $b})
                MERGE (a)-[:NEXT_ON_PAGE {page: $page}]->(b)
            """
            run_query(connection, query, {
                "a": left_id,
                "b": right_id,
                "page": page,
            })


def create_tables(connection: Memgraph, doc_id: str, tables: Dict[str, Dict[str, Any]]):
    for table_id, table in tables.items():
        page_number = table.get("page_number")

        query = """
            MERGE (t:Table {table_id: $table_id})
            SET t.text = $text,
                t.html = $html,
                t.caption = $caption,
                t.page_number = $page_number,
                t.file_path = $file_path
        """
        run_query(connection, query, {
            "table_id": table_id,
            "text": safe_text(table.get("text")),
            "html": safe_text(table.get("html"), HTML_LIMIT),
            "caption": table.get("caption"),
            "page_number": page_number,
            "file_path": table.get("file_path"),
        })

        if isinstance(page_number, int):
            query = """
                MATCH (p:Page {page_key: $page_key})
                MATCH (t:Table {table_id: $table_id})
                MERGE (p)-[:HAS_TABLE]->(t)
            """
            run_query(connection, query, {
                "page_key": f"{doc_id}::page::{page_number}",
                "table_id": table_id,
            })


def create_images(connection: Memgraph, doc_id: str, images: Dict[str, Dict[str, Any]]):
    for image_id, image in images.items():
        page_number = image.get("page_number")

        query = """
            MERGE (i:Image {image_id: $image_id})
            SET i.image_path = $image_path,
                i.caption = $caption,
                i.page_number = $page_number,
                i.extracted_image_path = $extracted_image_path
        """
        run_query(connection, query, {
            "image_id": image_id,
            "image_path": image.get("image_path"),
            "caption": image.get("caption"),
            "page_number": page_number,
            "extracted_image_path": image.get("extracted_image_path"),
        })

        if isinstance(page_number, int):
            query = """
                MATCH (p:Page {page_key: $page_key})
                MATCH (i:Image {image_id: $image_id})
                MERGE (p)-[:HAS_IMAGE]->(i)
            """
            run_query(connection, query, {
                "page_key": f"{doc_id}::page::{page_number}",
                "image_id": image_id,
            })


def link_special_elements(connection: Memgraph, elements: Dict[str, Dict[str, Any]], tables: Dict[str, Dict[str, Any]], images: Dict[str, Dict[str, Any]]):
    for table_id, table in tables.items():
        candidate_element_ids = []

        if table_id in elements:
            candidate_element_ids.append(table_id)

        explicit_element_id = table.get("element_id")
        if explicit_element_id and explicit_element_id in elements:
            candidate_element_ids.append(explicit_element_id)

        for eid in set(candidate_element_ids):
            query = """
                MATCH (e:Element {element_id: $element_id})
                MATCH (t:Table {table_id: $table_id})
                MERGE (e)-[:REPRESENTS_TABLE]->(t)
            """
            run_query(connection, query, {
                "element_id": eid,
                "table_id": table_id,
            })

    for element_id, elem in elements.items():
        if elem.get("type") == "Table" and element_id in tables:
            query = """
                MATCH (e:Element {element_id: $element_id})
                MATCH (t:Table {table_id: $table_id})
                MERGE (e)-[:REPRESENTS_TABLE]->(t)
            """
            run_query(connection, query, {
                "element_id": element_id,
                "table_id": element_id,
            })

    for image_id, image in images.items():
        candidate_element_ids = []

        if image_id in elements:
            candidate_element_ids.append(image_id)

        explicit_element_id = image.get("element_id")
        if explicit_element_id and explicit_element_id in elements:
            candidate_element_ids.append(explicit_element_id)

        for eid in set(candidate_element_ids):
            query = """
                MATCH (e:Element {element_id: $element_id})
                MATCH (i:Image {image_id: $image_id})
                MERGE (e)-[:REPRESENTS_IMAGE]->(i)
            """
            run_query(connection, query, {
                "element_id": eid,
                "image_id": image_id,
            })

    path_to_image_ids: Dict[str, List[str]] = {}
    for image_id, image in images.items():
        path = image.get("image_path")
        if path:
            path_to_image_ids.setdefault(path, []).append(image_id)

    for element_id, elem in elements.items():
        epath = elem.get("image_path")
        if epath and epath in path_to_image_ids:
            for image_id in path_to_image_ids[epath]:
                query = """
                    MATCH (e:Element {element_id: $element_id})
                    MATCH (i:Image {image_id: $image_id})
                    MERGE (e)-[:REPRESENTS_IMAGE]->(i)
                """
                run_query(connection, query, {
                    "element_id": element_id,
                    "image_id": image_id,
                })


def clear_database(connection: Memgraph):
    run_query(connection, "MATCH (n) DETACH DELETE n")


def import_to_memgraph(json_file: str, clear_existing: bool = True):
    print(f"📂 Loading JSON file: {json_file}")
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    doc_title = data.get("document_info", {}).get("title", "Untitled Document")
    doc_id = f"doc::{doc_title}"

    print("🔄 Normalizing data structure...")
    sections = normalize_hierarchy(data)
    elements = data.get("elements", {}) or {}
    tables = data.get("tables", {}) or {}
    images = data.get("images", {}) or {}
    pages = collect_pages(data)

    print(f"🔌 Connecting to Memgraph Cloud at {MEMGRAPH_HOST}...")

    connection = None
    try:
        connection = Memgraph(
            host=MEMGRAPH_HOST,
            port=MEMGRAPH_PORT,
            username=MEMGRAPH_USERNAME,
            password=MEMGRAPH_PASSWORD,
            encrypted=True
        )

        run_query(connection, "RETURN 1")
        print("✅ Connected successfully to Memgraph Cloud!")

        if clear_existing:
            print("🧹 Clearing existing data...")
            clear_database(connection)

        print("📝 Creating constraints...")
        create_constraints(connection)

        print("📄 Creating document...")
        create_document(connection, doc_id, data)

        print("📑 Creating pages...")
        create_pages(connection, doc_id, pages)

        print("📚 Creating sections...")
        create_sections(connection, doc_id, sections)

        print("🔤 Creating elements...")
        create_elements(connection, doc_id, elements)

        print("🔗 Linking elements to parents...")
        link_elements_to_parents(connection, sections, elements)

        print("📖 Preserving reading order...")
        preserve_reading_order(connection, elements)

        print("📊 Creating tables...")
        create_tables(connection, doc_id, tables)

        print("🖼️ Creating images...")
        create_images(connection, doc_id, images)

        print("🔗 Linking special elements...")
        link_special_elements(connection, elements, tables, images)

        print("\n" + "=" * 50)
        print("✅ IMPORT COMPLETE!")
        print("=" * 50)
        print(f"📄 Document: {doc_title}")
        print(f"📑 Pages: {len(pages)}")
        print(f"📚 Sections: {len(sections)}")
        print(f"   - Heading sections: {sum(1 for s in sections.values() if s.get('section_type') == 'heading')}")
        print(f"   - Definition sections: {sum(1 for s in sections.values() if s.get('section_type') == 'definition')}")
        print(f"🔤 Elements: {len(elements)}")
        print(f"📊 Tables: {len(tables)}")
        print(f"🖼️ Images: {len(images)}")
        print("=" * 50)

        result = connection.execute_and_fetch("MATCH (d:Document) RETURN d.title AS title LIMIT 1")
        first = next(result, None)
        if first:
            print(f"\n✅ Verification: Found document '{first['title']}' in database")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure your Memgraph Cloud instance is RUNNING")
        print("2. Verify your host, username, and password")
        print("3. Check if your IP is whitelisted if needed")
        print("4. Install dependency: pip install gqlalchemy")
        raise

    finally:
        print("🔌 Script finished")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python memgraph_import_elements_first.py <json_file> [--keep]")
        print("\nOptions:")
        print("  --keep    Keep existing data (don't clear database)")
        sys.exit(1)

    json_path = sys.argv[1]
    clear_existing = True

    if len(sys.argv) >= 3 and sys.argv[2] == "--keep":
        clear_existing = False
        print("⚠️  Keeping existing data (--keep flag detected)")

    import_to_memgraph(json_path, clear_existing=clear_existing)