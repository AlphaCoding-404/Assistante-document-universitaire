from transformers import logging
logging.set_verbosity_error()
import chromadb
from sentence_transformers import SentenceTransformer


class ChromaRetriever:

    def __init__(self, chunks):
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(name="university_docs")
        self.texts = []

        for i, chunk in enumerate(chunks):
            text = chunk.page_content
            self.texts.append(text)
            embedding = self.embedding_model.encode(text).tolist()

            self.collection.add(
                ids=[str(i)],
                documents=[text],
                embeddings=[embedding]
            )

    def search(self, query, top_k=3):
        query_embedding = self.embedding_model.encode(
            query
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        return results["documents"][0]