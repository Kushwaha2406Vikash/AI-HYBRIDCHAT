# config_example.py — copy to config.py and fill with real values.
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"

GEMINI_API_KEY = "" # your OpenAI API key

PINECONE_API_KEY = "" # your Pinecone API key
PINECONE_ENV = ""   # example
PINECONE_INDEX_NAME = ""
PINECONE_VECTOR_DIM = ""       # adjust to embedding model used (text-embedding-3-large ~ 3072? check your model); we assume 1536 for common OpenAI models — change if needed.