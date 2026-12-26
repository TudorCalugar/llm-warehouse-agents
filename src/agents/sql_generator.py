import os
import re
from typing import Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from src.database.duckdb_client import DuckDBClient
from src.retrieval.hybrid_retriever import HybridSchemaRetriever

load_dotenv()

SYSTEM_PROMPT = """You are an expert Data Warehouse SQL Engineer specializing in DuckDB.
Your task is to translate the user's natural language question into a single, valid, read-only DuckDB SQL query.

Rules:
1. Use ONLY the tables and columns provided in the schema below.
2. Generate ONLY a read-only SELECT (or WITH ... SELECT) query. Never use INSERT, UPDATE, DELETE, DROP, ALTER, or CREATE.
3. Return ONLY the raw SQL query — no explanations, no markdown formatting, no backticks.
4. For NYC Taxi data:
   - Join `yellow_trips` with `taxi_zones` using `PULocationID = LocationID` for pickups, or `DOLocationID = LocationID` for dropoffs.
   - Always use explicit table aliases when joining (e.g., t.tip_amount, z.Zone).
   - Add a sensible LIMIT (e.g., LIMIT 10 or LIMIT 20) for non-aggregated lists or ranking queries.
"""


def clean_sql_output(raw_text: str) -> str:
    """Extrage SQL-ul curat din răspunsul LLM (elimină eventuale blocuri markdown / <think>)."""
    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    return text.rstrip(";").strip() + ";"


class SQLGenerator:
    def __init__(self, model_name: Optional[str] = None, temperature: float = 0.0) -> None:
        self.model_name = model_name or os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY lipsește din .env!")

        self.llm = ChatGroq(
            model=self.model_name,
            api_key=api_key,
            temperature=temperature,
        )

    def format_schema_context(self, db_client: DuckDBClient, table_names: list[str]) -> str:
        """Construiește textul de schemă (tabel + coloane + tipuri) pentru prompt."""
        blocks: list[str] = []
        for table in table_names:
            cols = db_client.get_table_schema(table)
            col_lines = [f"  - {c['column_name']} ({c['column_type']})" for c in cols]
            blocks.append(f"Table: {table}\n" + "\n".join(col_lines))
        return "\n\n".join(blocks)

    def generate_sql(
        self,
        question: str,
        schema_context: str,
        previous_sql: Optional[str] = None,
        error_feedback: Optional[str] = None,
    ) -> str:
        """Generează un query DuckDB SQL (suportă și mod auto-corecție când primește eroare)."""
        user_content = f"Schema:\n{schema_context}\n\nQuestion: {question}"
        if previous_sql and error_feedback:
            user_content += (
                f"\n\nYour previous SQL failed:\n{previous_sql}\n"
                f"Error / Guardrail feedback:\n{error_feedback}\n"
                "Please fix the SQL query and return ONLY the corrected SQL."
            )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]
        response = self.llm.invoke(messages)
        return clean_sql_output(response.content)


def main() -> None:
    db = DuckDBClient()
    retriever = HybridSchemaRetriever(db)
    generator = SQLGenerator()

    test_questions = [
        "What is the average tip amount and trip distance?",
        "Which borough and zone name has the most pickups?",
        "Where do passengers leave the highest gratuity?",
    ]

    print(f"[INFO] Model activ: {generator.model_name}\n")
    for q in test_questions:
        hits = retriever.retrieve_hybrid(q, top_k=2)
        tables = [h["table_name"] for h in hits]
        schema_ctx = generator.format_schema_context(db, tables)
        sql = generator.generate_sql(q, schema_ctx)

        print(f"Q: {q}")
        print(f"   Tables (Hybrid): {tables}")
        print(f"   SQL:\n{sql}")
        print("-" * 60)

    db.close()


if __name__ == "__main__":
    main()


