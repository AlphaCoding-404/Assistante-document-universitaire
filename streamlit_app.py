import streamlit as st
from loader import load_documents
from splitter import split_documents
from bm25_retriever import BM25Retriever
from chroma_retriever import ChromaRetriever
from hybrid_retriever import HybridRetriever
from rag_pipeline import RAGPipeline
import os

#Configuration de page
st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="📚",
    layout="wide"
)

#TITRE
st.title("📚 Hybrid RAG Assistant")
st.markdown("""
Assistant universitaire utilisant :

- BM25 Retrieval
- ChromaDB Semantic Search
- TinyLlama
- Hybrid RAG
            """)

#Cache model + RAG
@st.cache_resource
def initialize_rag():
    BASE_DIR = os.path.dirname(
        os.path.abspath(__file__)
    )
    pdf_path = os.path.join(
        BASE_DIR,
        "data",
        "cours_deep_learning.pdf"
    )

    #Chargement des documents
    documents = load_documents(pdf_path)

    #Split des documents
    chunks = split_documents(documents)

    #BM25
    bm25 = BM25Retriever(chunks)

    #Stockage dans une bdd
    chroma = ChromaRetriever(chunks)

    #Hybrid
    hybrid = HybridRetriever(
        bm25,
        chroma
    )

    #RAG PIPELINE
    rag = RAGPipeline(hybrid)
    return rag, chunks

#Initialisation
with st.spinner("Chargement du modèle..."):
    rag, chunks = initialize_rag()

#SIDEBAR
with st.sidebar:
    st.header("Informations")
    st.write(f"Nombre de chunks : {len(chunks)}")
    st.write("LLM : TinyLlama 1.1B")
    st.write("Retrieval : BM25 + ChromaDB")
    st.write("Pipeline : Hybrid RAG")

#User input
question = st.text_area(
    "Pose ta question :",
    height = 120,
    placeholder="Exemple : Quelle est la différence entre CNN et RNN ?"
)

#Button
if st.button("Générer la réponse"):
    if question.strip()=="":
        st.warning(
            "Veuillez entrer une question."
        )
    else:
        with st.spinner(
            "Recherche et génération..."
        ):
            answer = rag.ask(question)
        st.subheader("Réponse")
        st.write(answer)
