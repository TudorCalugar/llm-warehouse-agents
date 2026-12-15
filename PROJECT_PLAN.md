# Master Project Plan: LLM-Based Multi-Agent Architecture for Querying Large-Scale Data Warehouses

> **Document Purpose:** This file serves as the single source of truth for the Master's Dissertation project (Big Data Master's Program, UVT - West University of Timișoara). It is structured both as a step-by-step execution roadmap and as a complete context-handover document for future AI sessions.

## 1. System Instructions for AI Assistants (Read First!)

When assisting the user with this project in any new or continuing conversation, **strictly follow these rules**:

1. **Incremental Execution (1 Step at a Time):** Never dump code or instructions for multiple steps at once. Execute **one micro-step at a time**, wait for the user to implement/test it, verify the output, and explain the concepts clearly before moving on.

2. **Explain the "Why" and "How":** The user needs to understand every architectural decision and piece of code so they can defend the thesis in front of the UVT committee and discuss it in technical interviews.

3. **Documentation-First Workflow:** After completing each step, help the user generate a clean `.md` log file inside `/docs/steps/` (summarizing what was built, architectural decisions, problems solved, and key metrics) and provide a clean `git commit` message so the GitHub repository stays up-to-date and serves as raw material for the final thesis and presentation.

4. **Dual-Purpose Alignment:** Keep the core implementation aligned with both **Big Data Engineering** (columnar storage, Parquet, OLAP execution plans, scalability) and **Text Mining / NLP** (hybrid semantic schema retrieval, entity linking, semantic parsing) so the user can leverage the SOTA and retrieval module for their *Text Mining* course as well.

## 2. Project Overview & Problem Statement

### Title

**English:** *LLM-Based Multi-Agent Architecture for Querying Large-Scale Data Warehouses*

**Romanian:** *Arhitectură Multi-Agent bazată pe modele lingvistice mari (LLM) pentru interogarea și analiza depozitelor de date de mari dimensiuni*

### Core Problem (Motivation)

In enterprise Big Data environments (dozens/hundreds of tables, millions/billions of rows), business users depend on data engineers to write complex analytical SQL queries. Using a naive single-LLM prompt ("Text-to-SQL") fails at scale due to:

1. **Context Overload ("Lost in the Middle"):** Passing 50–100 table schemas (DDL + metadata) degrades LLM reasoning, increases token costs/latency, and causes column/table hallucinations.

2. **Dialect & Syntax Errors:** LLMs frequently generate invalid SQL for analytical OLAP engines (e.g., DuckDB, ClickHouse) or misalign filter values with actual database content (e.g., `'Timisoara'` vs. `'Timișoara'`).

3. **Resource & Cost Hazards:** Unchecked LLM queries can trigger full table scans (`SELECT *` without `LIMIT`) or cartesian joins across tens of millions of rows, crashing or stalling analytical clusters.

### Proposed Solution

An autonomous **Multi-Agent System** built with **LangGraph** sitting between the user and an OLAP analytical engine (**DuckDB** over partitioned **Apache Parquet** files, optionally extensible to ClickHouse). Instead of a single prompt, specialized agents collaborate in a state machine with validation and self-correction loops.

## 3. Target System Architecture

```
[User Natural Language Query]
              │
              ▼
┌──────────────────────────────────────────────────────────┐
│ 1. Schema & Value Retriever Agent (Text Mining / RAG)    │
│    - Hybrid Search (BM25 + Dense Embeddings) over DDL &  │
│      table/column descriptions                           │
│    - Entity/Value linking (fuzzy match on sample values) │
└─────────────┬────────────────────────────────────────────┘
              │ (Top-K Relevant Tables + Sample Values)
              ▼
┌──────────────────────────────────────────────────────────┐
│ 2. SQL Generator Agent                                   │
│    - Translates NL query + filtered schema into OLAP SQL │
└─────────────┬────────────────────────────────────────────┘
              │ (Candidate SQL Query)
              ▼
┌──────────────────────────────────────────────────────────┐
│ 3. Guardrail & Cost Validator Agent (Big Data Control)   │
│    - Runs `EXPLAIN` to inspect query execution plan      │
│    - Blocks dangerous operations / excessive row scans   │
└─────────────┬────────────────────────────────────────────┘
              │ (Safe SQL)
              ▼
┌──────────────────────────────────────────────────────────┐
│ 4. Execution & Self-Correction Loop                      │
│    - Executes SQL on DuckDB / Parquet                    │
│    - If DB returns syntax/runtime error -> loops back to │
│      Agent 2 with error trace (max N retries)            │
└─────────────┬────────────────────────────────────────────┘
              │ (Query Results DataFrame)
              ▼
┌──────────────────────────────────────────────────────────┐
│ 5. Data Analyst & Visualization Agent                    │
│    - Summarizes insights in natural language             │
│    - Generates interactive chart (Plotly) in Streamlit   │
└──────────────────────────────────────────────────────────┘



```

## 4. Tech Stack

* **Language:** Python 3.11+

* **Agent Orchestration:** LangGraph + LangChain

* **OLAP / Big Data Engine:** DuckDB (querying partitioned Apache Parquet files directly)

* **Vector Store & Retrieval (Text Mining):** Qdrant (local mode) or ChromaDB + `rank_bm25` + HuggingFace Sentence-Transformers (e.g., `BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2`)

* **LLM Backbone:** Modular design supporting both API models (OpenAI / Groq / Gemini) and local open-weights models via Ollama (e.g., `qwen2.5-coder:7b` or `llama3.1:8b`)

* **UI / Demo Interface:** Streamlit + Plotly

* **Containerization & Reproducibility:** Docker & Docker Compose

## 5. Repository & Documentation Structure

```
multi-agent-bigdata-sql/
├── README.md                    # Main GitHub presentation (architecture, setup, benchmark results)
├── PROJECT_PLAN.md              # This master roadmap & AI context file
├── docker-compose.yml           # Reproducible environment setup
├── requirements.txt             # Python dependencies
├── data/                        # Local storage for Parquet datasets & metadata JSONs (gitignored raw files)
├── src/
│   ├── ingestion/               # Scripts to convert raw data to partitioned Parquet & extract schema metadata
│   ├── retrieval/               # Hybrid Search (BM25 + Vector) & Entity Linking (Text Mining core)
│   ├── agents/                  # LangGraph nodes, state definition, prompts, and graph compilation
│   ├── database/                # DuckDB connector, EXPLAIN plan parser, safe query executor
│   ├── evaluation/              # Benchmark scripts (Single-LLM Baseline vs. Multi-Agent System)
│   └── ui/                      # Streamlit web application
└── docs/
    ├── SOTA_NOTES.md            # Literature review notes (reusable for Text Mining course & Thesis Ch. 2)
    └── steps/                   # Step-by-step implementation logs for thesis writing & presentation
        ├── step_01_setup.md
        ├── step_02_data_warehouse.md
        └── ...



```

## 6. Step-by-Step Execution Roadmap (Micro-Steps)

### Phase 1: Foundation & Environment Setup

* **Step 1.1: Repository & Environment Initialization**

  * Create GitHub repo, folder structure, virtual environment (`venv`), `requirements.txt`, and `.gitignore`.

  * *Deliverable:* `docs/steps/step_01_setup.md` + initial commit.

* **Step 1.2: Dataset Selection & Big Data Storage Layer (Parquet + DuckDB)**

  * Select a multi-table large-scale dataset (e.g., **NYC TLC Trip Data** enriched with taxi zone lookups & weather/calendar tables, OR **Brazilian E-Commerce Olist** scaled/combined with synthetic multi-million row logs, OR **BIRD-SQL** benchmark schemas for standardized academic evaluation).

  * Convert raw data into partitioned **Apache Parquet** files, connect **DuckDB**, and benchmark raw query speed vs. CSV.

  * *Deliverable:* `docs/steps/step_02_data_warehouse.md` + commit.

### Phase 2: Text Mining & Schema Retrieval (Also serves Text Mining Course)

* **Step 2.1: Schema Metadata & Data Dictionary Extraction**

  * Automatically extract DDL, column statistics, sample values, and semantic descriptions into a structured JSON catalog.

* **Step 2.2: Hybrid Schema Linking (BM25 + Dense Embeddings)**

  * Implement lexical search (`BM25`) + semantic vector search (`Sentence-Transformers` + `Qdrant`/`Chroma`).

  * Evaluate `Recall@K` (does the retriever find the right tables among 50+ distractors?) and compare BM25 vs. Dense vs. Hybrid.

  * *Deliverable:* `docs/steps/step_03_schema_retrieval.md` + commit (Directly usable for the *Text Mining* project!).

* **Step 2.3: Entity / Value Linking**

  * Add fuzzy matching / embedding lookup for categorical column values so user terms map accurately to DB values.

### Phase 3: Multi-Agent System Construction (LangGraph)

* **Step 3.1: State Definition & Single-LLM Baseline**

  * Build a simple single-prompt Text-to-SQL baseline (passing full schema) to establish baseline accuracy and latency metrics.

* **Step 3.2: SQL Generator Node**

  * Build the generator agent consuming only the Top-K retrieved schemas and matched sample values.

* **Step 3.3: Big Data Guardrail (`EXPLAIN` Plan Analyzer)**

  * Implement pre-execution inspection using DuckDB's `EXPLAIN` output to detect full table scans, missing limits, or prohibited DDL/DML commands (`DROP`, `DELETE`, `UPDATE`).

* **Step 3.4: Execution & Self-Correction Loop**

  * Connect the executor node to DuckDB. Route SQL syntax/runtime errors back to the SQL Generator with the exact database error message (up to 3 retries).

  * *Deliverable:* `docs/steps/step_04_multi_agent_core.md` + commit.

### Phase 4: Visualization, UI & Containerization

* **Step 4.1: Analyst & Auto-Charting Node**

  * Add a post-execution node that generates a concise business summary and a dynamic Plotly chart configuration based on the returned DataFrame.

* **Step 4.2: Streamlit Interactive Dashboard & Dockerization**

  * Build a clean UI showing: User Query -> Retrieved Tables -> Generated SQL -> Execution Plan Status -> Data Table & Chart.

  * Package the app with `Dockerfile` and `docker-compose.yml`.

  * *Deliverable:* `docs/steps/step_05_ui_and_docker.md` + commit.

### Phase 5: Rigorous Experimental Evaluation (Thesis Chapter 5)

* **Step 5.1: Academic Benchmark & Scalability Testing**

  * Run comparative experiments: **Baseline (Single-LLM + Full Schema)** vs. **Multi-Agent (RAG + Guardrail + Self-Correction)**.

  * Measure:

    1. *Execution Accuracy (EX)* (% of queries returning exact expected results).

    2. *Self-Correction Recovery Rate* (% of failed first-draft queries fixed autonomously).

    3. *Schema Retrieval Recall@K* (BM25 vs. Dense vs. Hybrid).

    4. *End-to-End Latency & Scalability* across 1M, 10M, and 50M+ rows.

  * *Deliverable:* `docs/steps/step_06_evaluation_results.md` + charts for thesis defense.

## 7. Current Status Tracker

* **Current Step:** **Pasul 1.3** — Configurare DuckDB + descărcare și pregătire eșantion date (BIRD-SQL & NYC TLC Parquet).
* **Checklist:**
  * [x] **Pasul 1.1:** Structură foldere, `.venv`, `.gitignore` și inițializare GitHub (`llm-warehouse-agents`)
  * [x] **Pasul 1.2:** Instalare dependențe (`requirements.txt`) și configurare chei API (`.env`)
  * [ ] **Pasul 1.3:** Configurare DuckDB + descărcare eșantion date (BIRD-SQL & NYC TLC Parquet)
  * [ ] **Pasul 2.1:** Indexare metadate schemă + căutare lexicală BM25
  * [ ] **Pasul 2.2:** Căutare semantică (Dense Embeddings + Qdrant) + Hybrid Search (RRF)
  * [ ] **Pasul 2.3:** Evaluare Retrieval (`Recall@K`, `Precision@K`) pe BIRD-SQL
  * [ ] **Pasul 3.1:** Agent SQL Generator + Single-LLM Baseline
  * [ ] **Pasul 3.2:** Agent Validator (`EXPLAIN` cost guardrail) + buclă de auto-corecție (LangGraph)
  * [ ] **Pasul 3.3:** Agent Analyst (execuție + generare sumar și grafice)
  * [ ] **Pasul 4.1:** Interfață web Streamlit
  * [ ] **Pasul 4.2:** Benchmark comparativ (Multi-Agent vs. Baseline) + Docker
* **Completed Log:**
  * `2026-12-15` — **Pasul 1.1 finalizat:** Structura proiectului `llm-warehouse-agents`, mediul virtual `.venv`, `.gitignore` și documentația inițială.
  * `2026-12-15` — **Pasul 1.2 finalizat:** Instalare `requirements.txt`, configurare `.env` (`qwen/qwen3.8-27b`) / `.env.example` și validare conexiune DuckDB + Groq LLM.
