from loader import load_documents
from splitter import split_documents
from bm25_retriever import BM25Retriever
from chroma_retriever import ChromaRetriever
from hybrid_retriever import HybridRetriever
from rag_pipeline import RAGPipeline


# Load PDF

documents = load_documents(
    "data/cours_deep_learning.pdf"
)

# Chunking

chunks = split_documents(documents)

print(f"Nombre de chunks : {len(chunks)}")

# BM25

bm25 = BM25Retriever(chunks)

# ChromaDB

chroma = ChromaRetriever(chunks)

# Hybrid

hybrid = HybridRetriever(
    bm25,
    chroma
)

# RAG

rag = RAGPipeline(hybrid)

# Chat loop

while True:

    question = input("\nQuestion : ")

    if question.lower() == "exit":
        break

    answer = rag.ask(question)

    print("\nRéponse :")
    print(answer)