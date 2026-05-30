class HybridRetriever:

    def __init__(self, bm25_retriever, chroma_retriever):

        self.bm25 = bm25_retriever

        self.chroma = chroma_retriever

    def search(self, query, top_k=5):

        bm25_results = self.bm25.search(
            query,
            top_k=top_k
        )

        chroma_results = self.chroma.search(
            query,
            top_k=top_k
        )

        merged = bm25_results + chroma_results

        unique_results = list(dict.fromkeys(merged))

        return unique_results[:top_k]