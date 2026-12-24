import re
from typing import Any
from rank_bm25 import BM25Plus
from src.database.duckdb_client import DuckDBClient


# Descrieri semantice (Data Dictionary) pentru tabelele noastre.
# Ulterior pot fi extinse sau încărcate din JSON (ex. pentru scheme mari BIRD-SQL).
TABLE_DESCRIPTIONS: dict[str, str] = {
    "yellow_trips": (
        "NYC yellow taxi trip records (fact table). Contains pickup and dropoff timestamps, "
        "passenger count, trip distance in miles, pickup location ID (PULocationID), "
        "dropoff location ID (DOLocationID), payment type, fare amount, tip amount, tolls, "
        "taxes, congestion surcharge, airport fee, and total amount in USD."
    ),
    "taxi_zones": (
        "NYC taxi zone lookup table (dimension table). Maps numeric LocationID to geographic "
        "names: Borough (Manhattan, Queens, Brooklyn, Bronx, Staten Island), Zone name "
        "(e.g. JFK Airport, LaGuardia Airport, Times Square), and service_zone."
    ),
}


def tokenize(text: str) -> list[str]:
    """Tokenizare simplă lowercase + păstrare cuvinte alfanumerice."""
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25SchemaRetriever:
    """Retriever lexical BM25 peste metadatele schemelor din DuckDB."""

    def __init__(self, db_client: DuckDBClient) -> None:
        self.db_client = db_client
        self.documents: list[dict[str, Any]] = []
        self.bm25: BM25Plus | None = None
        self._build_index()

    def _build_index(self) -> None:
        tables = self.db_client.list_tables()
        tokenized_corpus: list[list[str]] = []

        for table in tables:
            cols = self.db_client.get_table_schema(table)
            col_text = ", ".join(f"{c['column_name']} ({c['column_type']})" for c in cols)
            desc = TABLE_DESCRIPTIONS.get(table, "")

            # Textul indexat combină numele tabelului, descrierea și toate coloanele
            full_text = f"Table: {table}. Description: {desc} Columns: {col_text}"
            self.documents.append(
                {
                    "table_name": table,
                    "description": desc,
                    "columns": cols,
                    "text": full_text,
                }
            )
            tokenized_corpus.append(tokenize(full_text))

        if tokenized_corpus:
            self.bm25 = BM25Plus(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        """Returnează Top-K tabele relevante pentru întrebarea utilizatorului."""
        if not self.bm25 or not self.documents:
            return []

        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        results = []
        for idx in ranked_indices:
            doc = self.documents[idx]
            results.append(
                {
                    "table_name": doc["table_name"],
                    "score": round(float(scores[idx]), 4),
                    "description": doc["description"],
                    "columns": doc["columns"],
                }
            )
        return results


if __name__ == "__main__":
    client = DuckDBClient()
    retriever = BM25SchemaRetriever(client)

    test_queries = [
        "What is the average tip amount and trip distance?",
        "Which borough and zone name has the most pickups?",
        "How many trips went to JFK Airport?",
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        hits = retriever.retrieve(q, top_k=2)
        for rank, hit in enumerate(hits, start=1):
            print(f"  {rank}. {hit['table_name']} (BM25 score: {hit['score']})")

    client.close()
