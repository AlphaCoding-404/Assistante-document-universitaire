from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, chunks):
        self.chunks = chunks

        self.texts = [chunk.page_content for chunk in chunks]

        self.tokenized_corpus = [
            text.lower().split()
            for text in self.texts
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query, top_k=3):

        tokenized_query = query.lower().split()

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = [self.texts[i] for i in ranked_indices]

        return results