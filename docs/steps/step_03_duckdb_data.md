# Pasul 1.3: Configurare DuckDB și Pregătire Date (NYC TLC Parquet)

## Ce am realizat
- Am creat `src/database/download_nyc_tlc.py` pentru descărcarea automată și reproductibilă a datelor brute (`data/raw/`) și conversia în format columnar Apache Parquet (`data/parquet/`):
  - `yellow_tripdata_2024-01.parquet` (~47.65 MB, **2.964.624 rânduri**, 19 coloane)
  - `taxi_zone_lookup.parquet` (**265 rânduri**, 4 coloane)
- Am construit `src/database/duckdb_client.py` (`DuckDBClient`), care:
  - înregistrează fișierele `.parquet` ca **VIEW-uri SQL virtuale** (`yellow_trips`, `taxi_zones`) direct în memorie, fără duplicarea datelor;
  - expune metode pentru listarea tabelelor (`list_tables`) și extragerea schemelor (`get_table_schema`);
  - oferă metoda `explain_query(sql)` pentru inspectarea planului de execuție DuckDB fără rularea efectivă a interogării (baza Agentului Guardrail);
  - execută interogări analitice (`execute_query`) și returnează rezultatele ca DataFrame pandas.

## Decizii tehnice
- Separarea `data/raw/` (Bronze) de `data/parquet/` (Silver) respectă pattern-ul standard de Data Engineering.
- Utilizarea `VIEW`-urilor peste Parquet permite agenților LLM să scrie SQL curat (ex. `FROM yellow_trips JOIN taxi_zones`) fără căi de fișiere dependente de sistemul de operare.
- Verificarea unui `JOIN` analitic pe ~3M rânduri confirmă funcționarea rapidă OLAP (ex. Manhattan: 2.646.948 curse, medie $22.38; Queens: 273.128 curse, medie $68.25).
