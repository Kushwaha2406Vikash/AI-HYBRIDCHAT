 TravelMate AI — Vietnam Travel RAG System

TravelMate AI is an AI-powered Vietnam Travel Planner built using LangChain, Pinecone, SentenceTransformer, and Gemini. It uses a custom vietnam_travel_dataset.json and Retrieval-Augmented Generation (RAG) to deliver accurate and reliable itineraries without hallucination. All answers come strictly from your dataset, ensuring correctness and consistency.

🚀 Features

RAG-Based Travel Planning using Pinecone vector search

Accurate city/route suggestions based only on dataset connections

Gemini-powered agent with structured formatting

Metadata cleaning system to prevent Pinecone errors

Custom dataset support with tags, regions, best time to visit, and connections

Embeddings using all-mpnet-base-v2

🧩 System Workflow

Load and parse the Vietnam dataset.

Convert records into documents and chunk using RecursiveCharacterTextSplitter.

Generate embeddings using SentenceTransformer.

Create Pinecone index (768D, cosine).

Clean metadata to match Pinecone’s primitive-only rules.

Upsert embeddings in batches.

Query Pinecone using sentence embeddings.

Feed retrieved context to Gemini via a LangChain Tool + Agent.

🤖 Agent Behavior (Strict Rules)

Use only retrieved RAG context.

Use predefined city connections (Hanoi ↔ Hue, Hoi An ↔ Da Nang, etc.).

Match user intent using tags (trekking, food, culture, beach, adventure).

Include best time to visit when available.

Follow a fixed response format: Summary → Recommended Places → Itinerary → Why These Places → Extra Tips.

Never hallucinate or invent locations.

▶️ How to Run
python pinecone_upload.py   # Upload dataset
python hybrid_chat.py       # Run the Travel Agent

Example Query
Plan a 5-day trip to Mekong Delta in Vietnam.

📁 Tech Stack

LangChain

Pinecone (Serverless AWS)

SentenceTransformer

Gemini 2.5 Flash Lite

Python
