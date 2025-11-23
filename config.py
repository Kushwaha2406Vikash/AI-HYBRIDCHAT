# config_example.py — copy to config.py and fill with real values.
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"

GEMINI_API_KEY = " AIzaSyA36ctpMbJ4Ddme1Otkd5TjaiTdhnZLVGM" # your OpenAI API key

PINECONE_API_KEY = "pcsk_4UtSgG_7eREAgRrNbvuGhUKkmkNZb3AbM1RkiJ5C3NCS6ddcTxpbB7kMPqzt1pkrmjz8Bd" # your Pinecone API key
PINECONE_ENV = "us-east-1"   # example
PINECONE_INDEX_NAME = "vietnam-travel"
PINECONE_VECTOR_DIM = 768       # adjust to embedding model used (text-embedding-3-large ~ 3072? check your model); we assume 1536 for common OpenAI models — change if needed.