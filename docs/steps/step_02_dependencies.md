# Pasul 1.2: Instalarea Dependențelor și Configurarea LLM API

## Ce am realizat
- Am creat `requirements.txt` cu bibliotecile esențiale pentru Big Data (`duckdb`, `pyarrow`, `pandas`), orchestrare Multi-Agent (`langgraph`, `langchain-groq`, `langchain-google-genai`) și Information Retrieval (`rank-bm25`, `qdrant-client`, `fastembed`).
- Am instalat toate dependențele în mediul virtual `.venv`.
- Am configurat `.env.example` (șablon public) și `.env` (chei API locale pentru Groq și Google Gemini), validând conexiunea cu modelul `qwen/qwen3.8-27b` și DuckDB 2.0.1.

## Decizii tehnice
- Utilizarea `fastembed` (bazat pe ONNX Runtime) în locul bibliotecilor grele bazate pe PyTorch reduce semnificativ timpul de instalare și consumul de memorie, păstrând performanța ridicată pentru generarea de embeddings.
- Selectarea modelului `qwen/qwen3.8-27b` pe Groq oferă latență scăzută și acuratețe ridicată pe sarcini de generare SQL și raționament structurat.
