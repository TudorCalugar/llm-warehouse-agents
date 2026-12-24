import re
from typing import Any
from rank_bm25 import BM25Plus
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.database.duckdb_client import DuckDBClient
from src.retrieval.bm25_retriever import TABLE_DESCRIPTIONS, tokenize


# 18 tabele distractor pentru a simula un Data Warehouse enterprise (20 tabele total)
DISTRACTOR_TABLES: dict[str, str] = {
    "weather_daily": "Daily weather observations including temperature, precipitation, snow depth, wind speed, and humidity by date.",
    "holidays_calendar": "Public holidays, weekend flags, fiscal quarters, and school calendar dates for reporting.",
    "drivers_roster": "Taxi driver profiles, license numbers, hire dates, shift schedules, and safety ratings.",
    "vehicles_fleet": "Fleet inventory with vehicle VIN, make, model, fuel type, registration year, and active status.",
    "vehicle_maintenance": "Maintenance logs, oil changes, tire replacements, repair costs, and mechanic shop IDs.",
    "fuel_transactions": "Gas station fuel purchases, gallons pumped, fuel price per gallon, and fleet card IDs.",
    "traffic_incidents": "Road accidents, construction closures, congestion alerts, and street severity levels.",
    "subway_ridership": "Daily NYC subway turnstile entries, exits, station names, and line identifiers.",
    "bus_routes": "Public bus routes, stop sequences, scheduled arrival times, and transit agency codes.",
    "bike_rentals": "CitiBike dock-to-dock bicycle rental durations, start station, end station, and subscriber type.",
    "parking_violations": "Parking ticket citations, fine amounts, violation codes, issuing precincts, and plate states.",
    "customers_loyalty": "Registered rider accounts, email addresses, loyalty tier, signup dates, and referral codes.",
    "support_tickets": "Customer service complaints, lost item reports, ticket status, resolution time, and agent IDs.",
    "promo_campaigns": "Marketing discount codes, campaign budgets, start and end dates, and redemption counts.",
    "invoices_billing": "Corporate billing invoices, invoice totals, due dates, payment status, and company tax IDs.",
    "employees_hr": "Company employee directory, departments, job titles, salaries, and manager IDs.",
    "api_usage_logs": "Backend API request logs, HTTP status codes, endpoint paths, latency ms, and client IPs.",
    "app_reviews": "Mobile app store ratings, user review text, app version, device OS, and sentiment score.",
}

# Set de evaluare: întrebare + tabelele ground-truth necesare pentru a răspunde corect
EVAL_DATASET: list[dict[str, Any]] = [
    {
        "query": "What is the average tip amount and trip distance?",
        "relevant": ["yellow_trips"],
        "type": "exact",
    },
    {
        "query": "Which borough and zone name has the most pickups?",
        "relevant": ["taxi_zones", "yellow_trips"],
        "type": "join",
    },
    {
        "query": "How many trips went to JFK Airport?",
        "relevant": ["taxi_zones", "yellow_trips"],
        "type": "join",
    },
    {
        "query": "Where do passengers leave the highest gratuity?",
        "relevant": ["yellow_trips", "taxi_zones"],
        "type": "synonym",
    },
    {
        "query": "Show total revenue from fares and tolls by payment method.",
        "relevant": ["yellow_trips"],
        "type": "exact",
    },
    {
        "query": "Which neighborhoods generate the longest cab rides?",
        "relevant": ["taxi_zones", "yellow_trips"],
        "type": "synonym",
    },
    {
        "query": "List the top 5 dropoff zones ordered by average total cost.",
        "relevant": ["taxi_zones", "yellow_trips"],
        "type": "join",
    },
    {
        "query": "How much did drivers spend on gas last month?",
        "relevant": ["fuel_transactions"],
        "type": "distractor_check",
    },
    {
        "query": "Find unresolved customer complaints about lost items.",
        "relevant": ["support_tickets"],
        "type": "distractor_check",
    },
    {
        "query": "Which cars in the fleet need repair or oil change?",
        "relevant": ["vehicle_maintenance", "vehicles_fleet"],
        "type": "distractor_check",
    },
]


def build_corpus() -> list[dict[str, Any]]:
    client = DuckDBClient()
    docs: list[dict[str, Any]] = []

    for table in client.list_tables():
        cols = client.get_table_schema(table)
        col_text = ", ".join(f"{c['column_name']} ({c['column_type']})" for c in cols)
        desc = TABLE_DESCRIPTIONS.get(table, "")
        docs.append(
            {
                "table_name": table,
                "text": f"Table: {table}. Description: {desc} Columns: {col_text}",
            }
        )
    client.close()

    for table, desc in DISTRACTOR_TABLES.items():
        docs.append(
            {
                "table_name": table,
                "text": f"Table: {table}. Description: {desc}",
            }
        )
    return docs


def compute_metrics(predicted: list[str], relevant: list[str], k: int) -> tuple[float, float]:
    top_k = predicted[:k]
    rel_set = set(relevant)
    hits = sum(1 for t in top_k if t in rel_set)
    recall = hits / len(rel_set) if rel_set else 0.0
    precision = hits / k if k > 0 else 0.0
    return recall, precision


def main() -> None:
    docs = build_corpus()
    print(f"[INFO] Corpus pregătit: {len(docs)} tabele (2 reale DuckDB + {len(DISTRACTOR_TABLES)} distractors)")

    # 1. Index BM25Plus
    tokenized_corpus = [tokenize(d["text"]) for d in docs]
    bm25 = BM25Plus(tokenized_corpus)

    # 2. Index Dense (FastEmbed + Qdrant)
    embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    embeddings = list(embed_model.embed([d["text"] for d in docs]))
    qdrant = QdrantClient(":memory:")
    collection = "eval_schema"
    qdrant.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=len(embeddings[0]), distance=Distance.COSINE),
    )
    qdrant.upsert(
        collection_name=collection,
        points=[
            PointStruct(id=i, vector=vec.tolist(), payload={"table_name": d["table_name"]})
            for i, (d, vec) in enumerate(zip(docs, embeddings))
        ],
    )

    k_values = [1, 2, 3]
    methods = ["BM25", "Dense", "Hybrid"]
    results: dict[str, dict[int, list[tuple[float, float]]]] = {
        m: {k: [] for k in k_values} for m in methods
    }

    rrf_k = 60
    for item in EVAL_DATASET:
        q = item["query"]
        rel = item["relevant"]

        # BM25 ranking
        bm25_scores = bm25.get_scores(tokenize(q))
        bm25_ranked = sorted(
            [(docs[i]["table_name"], float(bm25_scores[i])) for i in range(len(docs))],
            key=lambda x: x[1],
            reverse=True,
        )
        bm25_tables = [t for t, _ in bm25_ranked]

        # Dense ranking
        q_vec = next(embed_model.embed([q])).tolist()
        dense_res = qdrant.query_points(collection_name=collection, query=q_vec, limit=len(docs))
        dense_tables = [p.payload["table_name"] for p in dense_res.points]

        # Hybrid RRF (ignorăm voturile BM25 cu scor <= 0)
        rrf_scores: dict[str, float] = {}
        for rank, (tbl, sc) in enumerate(bm25_ranked, start=1):
            if sc > 0:
                rrf_scores[tbl] = rrf_scores.get(tbl, 0.0) + 1.0 / (rrf_k + rank)
        for rank, tbl in enumerate(dense_tables, start=1):
            rrf_scores[tbl] = rrf_scores.get(tbl, 0.0) + 1.0 / (rrf_k + rank)
        hybrid_tables = [t for t, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)]

        for m, ranked_list in [("BM25", bm25_tables), ("Dense", dense_tables), ("Hybrid", hybrid_tables)]:
            for k in k_values:
                results[m][k].append(compute_metrics(ranked_list, rel, k))

    print("\n=== Rezultate Benchmark Retrieval (20 tabele, 10 interogări) ===")
    print(f"{'Metoda':<10} | {'R@1':>6} | {'R@2':>6} | {'R@3':>6} | {'P@2':>6} | {'P@3':>6}")
    print("-" * 55)
    for m in methods:
        r1 = sum(x[0] for x in results[m][1]) / len(EVAL_DATASET)
        r2 = sum(x[0] for x in results[m][2]) / len(EVAL_DATASET)
        r3 = sum(x[0] for x in results[m][3]) / len(EVAL_DATASET)
        p2 = sum(x[1] for x in results[m][2]) / len(EVAL_DATASET)
        p3 = sum(x[1] for x in results[m][3]) / len(EVAL_DATASET)
        print(f"{m:<10} | {r1:>5.1%} | {r2:>5.1%} | {r3:>5.1%} | {p2:>5.1%} | {p3:>5.1%}")


if __name__ == "__main__":
    main()
