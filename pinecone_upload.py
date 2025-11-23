import json
import getpass
import uuid
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()

# ====================================================
# 1. Google API Key (optional, but safe check)
# ====================================================
if not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google API key: ")

# ====================================================
# CLEAN METADATA FOR PINECONE (MOST IMPORTANT FIX)
# ====================================================
def clean_metadata(meta: dict):
    clean = {}
    import json

    for k, v in meta.items():
        # Allowed primitive types
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v

        # Allowed list of primitives
        elif isinstance(v, list) and all(isinstance(i, (str, int, float, bool)) for i in v):
            clean[k] = v

        # Everything else → convert to JSON string
        else:
            clean[k] = json.dumps(v)

    return clean

# ====================================================
# 2. Build metadata
# ====================================================
def metadata_func(record: dict) -> dict:
    return {
        "id": record.get("id"),
        "name": record.get("name"),
        "type": record.get("type"),
        "region": record.get("region"),
        "tags": record.get("tags", []),
        "best_time_to_visit": record.get("best_time_to_visit"),
        "connections": record.get("connections", []),   # will be cleaned later
    }

# ====================================================
# 3. Build page content
# ====================================================
def build_page_content(record: dict) -> str:
    return (
        f"Name: {record.get('name')}\n"
        f"Type: {record.get('type')}\n"
        f"Region: {record.get('region')}\n\n"
        f"Description:\n{record.get('description')}\n\n"
        f"Semantic Meaning:\n{record.get('semantic_text')}\n\n"
        f"Tags: {', '.join(record.get('tags', []))}\n"
    )

# ====================================================
# 4. Load JSON
# ====================================================
with open("./vietnam_travel_dataset.json", "r", encoding="utf-8") as f:
    json_records = json.load(f)

# ====================================================
# 5. Convert to Documents
# ====================================================
documents = [
    Document(
        page_content=build_page_content(record),
        metadata=metadata_func(record)
    )
    for record in json_records
]

# ====================================================
# 6. Split documents
# ====================================================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunked_docs = splitter.split_documents(documents)
print(chunked_docs[0].page_content)
print(chunked_docs[0].metadata)
print(f"Total chunks created: {len(chunked_docs)}")

# ====================================================
# 7. Generate Embeddings (all-mpnet-base-v2 = 768D)
# ====================================================
embedding_model = SentenceTransformer("all-mpnet-base-v2")

texts = [doc.page_content for doc in chunked_docs]
vectors = embedding_model.encode(texts, show_progress_bar=True).tolist()

print("Embeddings generated successfully!")

# ====================================================
# 8. Connect to Pinecone
# ====================================================
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME")

# Create Pinecone index if needed
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print("Index created!")

index = pc.Index(index_name)

# ====================================================
# 9. Prepare Upsert Payload
# ====================================================
upsert_payload = []

for i, doc in enumerate(chunked_docs):
    vector_id = str(uuid.uuid4())

    # clean metadata (prevent Pinecone 400 error)
    cleaned_meta = clean_metadata(doc.metadata)

    meta = {
        "text": doc.page_content,   # full text
        **cleaned_meta              # cleaned metadata
    }

    upsert_payload.append({
        "id": vector_id,
        "values": vectors[i],
        "metadata": meta
    })

# ====================================================
# 10. Upload to Pinecone in Batches
# ====================================================
print("Uploading to Pinecone...")

batch_size = 100

for i in range(0, len(upsert_payload), batch_size):
    batch = upsert_payload[i: i + batch_size]
    index.upsert(vectors=batch)
    print(f"Uploaded {i + len(batch)} / {len(upsert_payload)}")

print("🎉 Upload completed successfully!")
