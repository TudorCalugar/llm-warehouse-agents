from typing import Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from fastembed import TextEmbedding

from src.database.duckdb_client import DuckDBClient
from src.retrieval.bm25_retriever import BM25SchemaRetriever


class HybridSchemaRetriever:
    """
    Hybrid Schema Retriever: combină căutarea lexicală (BM25Plus) cu
    căutarea semantică (Dense Embeddings via FastEmbed + Qdrant) folosind
    Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        db_client: DuckDBClient,
        model_name: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 60,
    ) -> None:
        self.db_client = db_client
        self.rrf_k = rrf_k
        self.bm25_retriever = BM25SchemaRetriever(db_client)

        print(f"[INIT] Se încarcă modelul de embeddings: {model_name}...")
        self.embed_model = TextEmbedding(model_name=model_name)

        # Qdrant în memorie (nu necesită server Docker pentru testele locale)
        self.qdrant = QdrantClient(":memory:")
        self.collection_name = "schema_metadata"
        self._build_vector_index()

    def _build_vector_index(self) -> None:
        docs = self.bm25_retriever.documents
        if not docs:
            return

        texts = [doc["text"] for doc in docs]
        embeddings = list(self.embed_model.embed(texts))
        vector_size = len(embeddings[0])

        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=idx,
                vector=vec.tolist(),
                payload={
                    "table_name": doc["table_name"],
                    "description": doc["description"],
                },
            )
            for idx, (doc, vec) in enumerate(zip(docs, embeddings))
        ]
        self.qdrant.upsert(collection_name=self.collection_name, points=points)
        print(f"[OK] Indexate {len(points)} tabele în Qdrant ({vector_size} dimensiuni).")

    def retrieve_dense(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        """Căutare pur semantică (Dense Embeddings + Qdrant)."""
        query_vec = next(self.embed_model.embed([query])).tolist()
        response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k,
        )
        return [
            {
                "table_name": point.payload["table_name"],
                "score": round(float(point.score), 4),
            }
            for point in response.points
        ]

    def retrieve_hybrid(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        """Combină BM25Plus + Dense Qdrant folosind Reciprocal Rank Fusion (RRF)."""
        all_tables_count = len(self.bm25_retriever.documents)
        bm25_hits = self.bm25_retriever.retrieve(query, top_k=all_tables_count)
        dense_hits = self.retrieve_dense(query, top_k=all_tables_count)

        rrf_scores: dict[str, float] = {}
        bm25_map = {h["table_name"]: h["score"] for h in bm25_hits}
        dense_map = {h["table_name"]: h["score"] for h in dense_hits}

        for rank, hit in enumerate(bm25_hits, start=1):
            if hit["score"] > 0:
                tbl = hit["table_name"]
                rrf_scores[tbl] = rrf_scores.get(tbl, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, hit in enumerate(dense_hits, start=1):
            tbl = hit["table_name"]
            rrf_scores[tbl] = rrf_scores.get(tbl, 0.0) + 1.0 / (self.rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [
            {
                "table_name": tbl,
                "rrf_score": round(score, 5),
                "bm25_score": bm25_map.get(tbl, 0.0),
                "dense_score": dense_map.get(tbl, 0.0),
            }
            for tbl, score in ranked
        ]


if __name__ == "__main__":
    client = DuckDBClient()
    retriever = HybridSchemaRetriever(client)

    test_queries = [
        "What is the average tip amount and trip distance?",
        "Which borough and zone name has the most pickups?",
        "How many trips went to JFK Airport?",
        "Where do passengers leave the highest gratuity?",  # test sinonim: gratuity vs tip
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        bm25_res = retriever.bm25_retriever.retrieve(q, top_k=2)
        dense_res = retriever.retrieve_dense(q, top_k=2)
        hybrid_res = retriever.retrieve_hybrid(q, top_k=2)

        print("  [BM25]   ", [(r["table_name"], r["score"]) for r in bm25_res])
        print("  [Dense]  ", [(r["table_name"], r["score"]) for r in dense_res])
        print("  [Hybrid] ", [(r["table_name"], r["rrf_score"]) for r in hybrid_res])

    client.close()

