import os
import uuid
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import time

# ============================================
# CONFIGURATION
# ============================================

# Qdrant configuration - For Qdrant Cloud:
QDRANT_URL = "your-qdrant-cloud-url"  # e.g., "https://xyz.cloud.qdrant.io:6333"
QDRANT_API_KEY = "your-api-key-here"

# Collection settings
COLLECTION_NAME = "my_embeddings_collection"
VECTOR_SIZE = 384  # For all-MiniLM-L6-v2

# Embedding model
MODEL_NAME = "all-MiniLM-L6-v2"

# ============================================
# INITIALIZATION
# ============================================

def initialize_client():
    """Initialize Qdrant client"""
    try:
        client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=60
        )
        print("✅ Qdrant client initialized")
        return client
    except Exception as e:
        print(f"❌ Error initializing client: {e}")
        return None

def initialize_embedding_model():
    """Initialize sentence transformer model"""
    try:
        model = SentenceTransformer(MODEL_NAME)
        print(f"✅ Embedding model loaded: {MODEL_NAME}")
        print(f"   Vector dimension: {model.get_sentence_embedding_dimension()}")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

# ============================================
# COLLECTION MANAGEMENT
# ============================================

def create_collection(client, collection_name: str, vector_size: int):
    """Create a new collection"""
    try:
        # Check if collection exists
        collections = client.get_collections().collections
        existing_names = [col.name for col in collections]
        
        if collection_name in existing_names:
            print(f"⚠️  Collection '{collection_name}' already exists")
            return False
        
        # Create new collection
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )
        print(f"✅ Collection '{collection_name}' created successfully")
        return True
    except Exception as e:
        print(f"❌ Error creating collection: {e}")
        return False

def delete_collection(client, collection_name: str):
    """Delete a collection"""
    try:
        client.delete_collection(collection_name)
        print(f"✅ Collection '{collection_name}' deleted")
        return True
    except Exception as e:
        print(f"❌ Error deleting collection: {e}")
        return False

def get_collection_info(client, collection_name: str):
    """Get collection information"""
    try:
        # Try to get collection info - this will fail if collection doesn't exist
        info = client.get_collection(collection_name)
        print(f"\n📊 Collection Info:")
        print(f"   Name: {collection_name}")
        print(f"   Vectors count: {info.vectors_count}")
        print(f"   Points count: {info.points_count}")
        print(f"   Status: {info.status}")
        return info
    except Exception as e:
        print(f"❌ Error getting collection info: {e}")
        print(f"   Make sure collection '{collection_name}' exists and Qdrant is accessible")
        return None

# ============================================
# EMBEDDING GENERATION
# ============================================

def generate_embeddings(model, texts: List[str]) -> List[List[float]]:
    """Generate embeddings for list of texts"""
    if model is None:
        print("❌ Model not initialized")
        return []
    embeddings = model.encode(texts)
    return embeddings.tolist()

# ============================================
# POINT OPERATIONS
# ============================================

def upsert_points(client, collection_name: str, points: List[PointStruct]):
    """Insert or update points in collection"""
    try:
        operation_info = client.upsert(
            collection_name=collection_name,
            points=points
        )
        print(f"✅ Upserted {len(points)} points")
        return operation_info
    except Exception as e:
        print(f"❌ Error upserting points: {e}")
        return None

def add_documents(client, model, collection_name: str, documents: List[Dict[str, Any]]):
    """Add documents with embeddings to collection"""
    points = []
    
    for doc in documents:
        # Generate embedding
        embedding = generate_embeddings(model, [doc["text"]])[0]
        
        # Create point
        point = PointStruct(
            id=doc.get("id", str(uuid.uuid4())),
            vector=embedding,
            payload={
                "text": doc["text"],
                "metadata": doc.get("metadata", {}),
                "timestamp": doc.get("timestamp", "")
            }
        )
        points.append(point)
    
    # Upsert points
    return upsert_points(client, collection_name, points)

# ============================================
# SEARCH OPERATIONS - FIXED VERSIONS
# ============================================

def search_similar(client, model, collection_name: str, query: str, limit: int = 5):
    """Search for similar documents"""
    try:
        # Generate query embedding
        query_embedding = generate_embeddings(model, [query])[0]
        
        # Search using the correct method
        results = client.query_points(
            collection_name=collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True
        )
        
        return results.points if hasattr(results, 'points') else []
    except Exception as e:
        print(f"❌ Error in search: {e}")
        return []

def search_with_filter(client, model, collection_name: str, query: str, 
                       filter_condition: Dict, limit: int = 5):
    """Search with filters"""
    try:
        query_embedding = generate_embeddings(model, [query])[0]
        
        # Create filter
        filter_obj = Filter(
            must=[
                FieldCondition(
                    key="metadata.category",
                    match=MatchValue(value=filter_condition["category"])
                )
            ]
        )
        
        results = client.query_points(
            collection_name=collection_name,
            query=query_embedding,
            query_filter=filter_obj,
            limit=limit,
            with_payload=True
        )
        
        return results.points if hasattr(results, 'points') else []
    except Exception as e:
        print(f"❌ Error in filtered search: {e}")
        return []

def scroll_points(client, collection_name: str, limit: int = 10):
    """Scroll through points"""
    try:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=limit,
            with_payload=True,
            with_vectors=False
        )
        return points
    except Exception as e:
        print(f"❌ Error scrolling points: {e}")
        return []

# ============================================
# ADVANCED FEATURES
# ============================================

def create_payload_index(client, collection_name: str, field_name: str):
    """Create index on payload field for faster filtering"""
    from qdrant_client.models import PayloadSchemaType
    
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=PayloadSchemaType.KEYWORD
        )
        print(f"✅ Created index on '{field_name}'")
        return True
    except Exception as e:
        print(f"❌ Error creating index: {e}")
        return False

def recommend_points(client, collection_name: str, positive_ids: List[str], 
                     negative_ids: List[str] = None, limit: int = 5):
    """Recommend points based on positive/negative examples"""
    try:
        from qdrant_client.models import RecommendExample
        
        positive_examples = [RecommendExample(id=pid) for pid in positive_ids]
        negative_examples = None
        
        if negative_ids:
            negative_examples = [RecommendExample(id=nid) for nid in negative_ids]
        
        results = client.recommend(
            collection_name=collection_name,
            positive=positive_examples,
            negative=negative_examples,
            limit=limit,
            with_payload=True
        )
        
        return results
    except Exception as e:
        print(f"❌ Error in recommendation: {e}")
        return []

def batch_search(client, model, collection_name: str, queries: List[str], limit: int = 3):
    """Perform batch search for multiple queries"""
    try:
        # Generate embeddings for all queries
        query_embeddings = generate_embeddings(model, queries)
        
        # Prepare batch search requests
        from qdrant_client.models import QueryRequest
        
        searches = []
        for qe in query_embeddings:
            searches.append(
                QueryRequest(
                    query=qe,
                    limit=limit,
                    with_payload=True
                )
            )
        
        # Perform batch search
        results = client.query_batch_points(
            collection_name=collection_name,
            requests=searches
        )
        
        return results
    except Exception as e:
        print(f"❌ Error in batch search: {e}")
        return []

# ============================================
# CONNECTION TEST
# ============================================

def test_connection(client):
    """Test the Qdrant connection"""
    try:
        # Try to get collections info
        collections = client.get_collections()
        print(f"✅ Successfully connected to Qdrant")
        print(f"   Available collections: {[col.name for col in collections.collections]}")
        return True
    except Exception as e:
        print(f"❌ Failed to connect to Qdrant: {e}")
        print("\nTroubleshooting tips:")
        print("1. Check your QDRANT_URL - should include port (e.g., :6333)")
        print("2. Verify your API key is correct")
        print("3. Make sure Qdrant Cloud instance is running")
        print("4. Check your internet connection")
        print("5. If using local Qdrant, ensure it's running with: docker run -p 6333:6333 qdrant/qdrant")
        return False

# ============================================
# EXAMPLE USAGE
# ============================================

def main():
    """Main function with example usage"""
    
    # 1. Initialize
    print("=" * 50)
    print("QDRANT EMBEDDINGS DEMO")
    print("=" * 50)
    
    client = initialize_client()
    if not client:
        print("❌ Failed to initialize client. Exiting.")
        return
    
    # Test connection first
    if not test_connection(client):
        print("❌ Connection failed. Please check your configuration.")
        return
    
    model = initialize_embedding_model()
    if not model:
        print("❌ Failed to load model. Exiting.")
        return
    
    # 2. Create collection
    print("\n" + "=" * 50)
    print("CREATING COLLECTION")
    print("=" * 50)
    create_collection(client, COLLECTION_NAME, VECTOR_SIZE)
    
    # Small delay to ensure collection is created
    time.sleep(1)
    
    # 3. Add sample documents
    print("\n" + "=" * 50)
    print("ADDING SAMPLE DOCUMENTS")
    print("=" * 50)
    
    sample_documents = [
        {
            "id": "doc1",
            "text": "Qdrant is a vector database for high-performance similarity search.",
            "metadata": {"category": "database", "author": "John"},
            "timestamp": "2024-01-01"
        },
        {
            "id": "doc2",
            "text": "Machine learning models can be used to generate embeddings for text.",
            "metadata": {"category": "machine learning", "author": "Jane"},
            "timestamp": "2024-01-02"
        },
        {
            "id": "doc3",
            "text": "Vector embeddings are numerical representations of data in high-dimensional space.",
            "metadata": {"category": "embeddings", "author": "John"},
            "timestamp": "2024-01-03"
        },
        {
            "id": "doc4",
            "text": "Similarity search finds vectors that are closest to a query vector.",
            "metadata": {"category": "search", "author": "Alice"},
            "timestamp": "2024-01-04"
        },
        {
            "id": "doc5",
            "text": "Python is a popular programming language for data science and AI.",
            "metadata": {"category": "programming", "author": "Bob"},
            "timestamp": "2024-01-05"
        }
    ]
    
    add_documents(client, model, COLLECTION_NAME, sample_documents)
    
    # 4. Get collection info
    print("\n" + "=" * 50)
    print("COLLECTION INFORMATION")
    print("=" * 50)
    get_collection_info(client, COLLECTION_NAME)
    
    # 5. Perform search
    print("\n" + "=" * 50)
    print("SIMILARITY SEARCH")
    print("=" * 50)
    
    query = "What is a vector database?"
    results = search_similar(client, model, COLLECTION_NAME, query, limit=3)
    
    if results:
        print(f"\nQuery: '{query}'")
        print("\nTop results:")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. Score: {result.score:.4f}")
            print(f"   Text: {result.payload['text']}")
            print(f"   Category: {result.payload['metadata']['category']}")
    else:
        print("No results found or search failed")
    
    # 6. Create payload index for faster filtering
    print("\n" + "=" * 50)
    print("CREATING PAYLOAD INDEX")
    print("=" * 50)
    create_payload_index(client, COLLECTION_NAME, "metadata.category")
    
    # 7. Search with filters
    print("\n" + "=" * 50)
    print("SEARCH WITH FILTERS")
    print("=" * 50)
    
    filtered_query = "data representation"
    filter_condition = {"category": "embeddings"}
    filtered_results = search_with_filter(
        client, model, COLLECTION_NAME, filtered_query, filter_condition, limit=2
    )
    
    if filtered_results:
        print(f"\nQuery: '{filtered_query}'")
        print(f"Filter: category = embeddings")
        for i, result in enumerate(filtered_results, 1):
            print(f"\n{i}. Score: {result.score:.4f}")
            print(f"   Text: {result.payload['text']}")
    
    # 8. Scroll through all points
    print("\n" + "=" * 50)
    print("ALL POINTS IN COLLECTION")
    print("=" * 50)
    
    points = scroll_points(client, COLLECTION_NAME, limit=10)
    if points:
        for point in points:
            print(f"\nID: {point.id}")
            print(f"Text: {point.payload['text']}")
            print(f"Metadata: {point.payload['metadata']}")
    else:
        print("No points found or scroll failed")
    
    print("\n" + "=" * 50)
    print("DEMO COMPLETED SUCCESSFULLY")
    print("=" * 50)

if __name__ == "__main__":
    main()