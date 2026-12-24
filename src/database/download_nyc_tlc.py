import urllib.request
from pathlib import Path
import duckdb

# Definim căile relative față de rădăcina proiectului
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"
PARQUET_DIR = BASE_DIR / "data" / "parquet"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PARQUET_DIR.mkdir(parents=True, exist_ok=True)

# URL-uri oficiale NYC TLC (Yellow Taxi - ianuarie 2024 + Taxi Zone Lookup)
YELLOW_TAXI_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet"
ZONE_LOOKUP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

raw_trips_path = RAW_DIR / "yellow_tripdata_2024-01.parquet"
raw_zones_path = RAW_DIR / "taxi_zone_lookup.csv"

parquet_trips_path = PARQUET_DIR / "yellow_tripdata_2024-01.parquet"
parquet_zones_path = PARQUET_DIR / "taxi_zone_lookup.parquet"


def download_file(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[SKIP] {dest.name} există deja.")
        return
    print(f"[DOWNLOAD] Se descarcă {dest.name}...")
    urllib.request.urlretrieve(url, dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[OK] Descărcat {dest.name} ({size_mb:.2f} MB)")


def main() -> None:
    # 1. Descărcăm fișierele brute în data/raw/
    download_file(YELLOW_TAXI_URL, raw_trips_path)
    download_file(ZONE_LOOKUP_URL, raw_zones_path)

    # 2. Folosim DuckDB pentru a converti CSV -> Parquet și a copia trips în data/parquet/
    con = duckdb.connect()

    if not parquet_zones_path.exists():
        print("[CONVERT] Conversie taxi_zone_lookup.csv -> Parquet...")
        con.execute(
            f"""
            COPY (SELECT * FROM read_csv_auto('{raw_zones_path.as_posix()}'))
            TO '{parquet_zones_path.as_posix()}' (FORMAT PARQUET);
            """
        )
        print("[OK] Salvat data/parquet/taxi_zone_lookup.parquet")

    if not parquet_trips_path.exists():
        print("[COPY] Copiere yellow_tripdata_2024-01.parquet în data/parquet/...")
        parquet_trips_path.write_bytes(raw_trips_path.read_bytes())
        print("[OK] Salvat data/parquet/yellow_tripdata_2024-01.parquet")

    # 3. Verificare rapidă cu DuckDB (query analitic JOIN direct pe Parquet)
    trips_count = con.execute(
        f"SELECT COUNT(*) FROM '{parquet_trips_path.as_posix()}'"
    ).fetchone()[0]
    zones_count = con.execute(
        f"SELECT COUNT(*) FROM '{parquet_zones_path.as_posix()}'"
    ).fetchone()[0]

    print(f"\n--- Verificare DuckDB ---")
    print(f"Total curse (yellow_tripdata_2024-01): {trips_count:,}")
    print(f"Total zone (taxi_zone_lookup):         {zones_count:,}")

    sample_query = f"""
        SELECT 
            z.Borough,
            COUNT(*) AS num_trips,
            ROUND(AVG(t.total_amount), 2) AS avg_total_usd
        FROM '{parquet_trips_path.as_posix()}' t
        JOIN '{parquet_zones_path.as_posix()}' z
            ON t.PULocationID = z.LocationID
        GROUP BY z.Borough
        ORDER BY num_trips DESC
        LIMIT 5;
    """
    print("\nTop 5 cartiere după numărul de curse:")
    print(con.execute(sample_query).df().to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
