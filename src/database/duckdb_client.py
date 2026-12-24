from pathlib import Path
from typing import Any
import duckdb
import pandas as pd


class DuckDBClient:
    """Wrapper reutilizabil peste DuckDB care expune fișierele Parquet ca tabele/view-uri."""

    def __init__(self, parquet_dir: Path | None = None) -> None:
        base_dir = Path(__file__).resolve().parents[2]
        self.parquet_dir = parquet_dir or (base_dir / "data" / "parquet")
        self.con = duckdb.connect(database=":memory:")
        self._register_parquet_views()

    def _register_parquet_views(self) -> None:
        """Înregistrează fiecare fișier .parquet din data/parquet/ ca VIEW SQL."""
        views_map = {
            "yellow_trips": self.parquet_dir / "yellow_tripdata_2024-01.parquet",
            "taxi_zones": self.parquet_dir / "taxi_zone_lookup.parquet",
        }
        for view_name, path in views_map.items():
            if path.exists():
                self.con.execute(
                    f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM '{path.as_posix()}';"
                )

    def list_tables(self) -> list[str]:
        """Returnează lista tabelelor/view-urilor disponibile."""
        rows = self.con.execute("SHOW TABLES;").fetchall()
        return [row[0] for row in rows]

    def get_table_schema(self, table_name: str) -> list[dict[str, str]]:
        """Returnează coloanele și tipurile de date pentru un tabel."""
        df = self.con.execute(f"DESCRIBE {table_name};").df()
        return [
            {"column_name": row["column_name"], "column_type": row["column_type"]}
            for _, row in df.iterrows()
        ]

    def explain_query(self, sql: str) -> str:
        """Returnează planul de execuție DuckDB fără a rula interogarea."""
        rows = self.con.execute(f"EXPLAIN {sql}").fetchall()
        return "\n".join(row[1] for row in rows)

    def execute_query(self, sql: str) -> pd.DataFrame:
        """Execută un query SQL și returnează rezultatul ca DataFrame."""
        return self.con.execute(sql).df()

    def close(self) -> None:
        self.con.close()


if __name__ == "__main__":
    client = DuckDBClient()
    tables = client.list_tables()
    print("Tabele înregistrate:", tables)

    for tbl in tables:
        cols = client.get_table_schema(tbl)
        print(f"\nSchema `{tbl}` ({len(cols)} coloane):")
        for c in cols[:5]:
            print(f"  - {c['column_name']}: {c['column_type']}")
        if len(cols) > 5:
            print(f"  ... (+{len(cols) - 5} coloane)")

    test_sql = """
        SELECT z.Borough, COUNT(*) AS trips
        FROM yellow_trips t
        JOIN taxi_zones z ON t.PULocationID = z.LocationID
        GROUP BY z.Borough
        ORDER BY trips DESC
        LIMIT 3;
    """
    print("\n--- EXPLAIN Plan (preview) ---")
    print(client.explain_query(test_sql)[:400] + "\n...")
    print("\n--- Rezultat test ---")
    print(client.execute_query(test_sql).to_string(index=False))
    client.close()
