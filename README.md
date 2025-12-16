# RAG Tool with PostgreSQL/pgvector and AutoGen

A Retrieval-Augmented Generation (RAG) tool that uses PostgreSQL with pgvector for vector storage and AutoGen 0.4+ with Anthropic Claude for AI-powered question answering.

## Features

- **Document Ingestion**: Recursively import text files from directories
- **Vector Search**: Semantic search using pgvector's HNSW index with cosine similarity
- **RAG Queries**: Answer questions using retrieved context via Anthropic Claude
- **Deduplication**: Automatically skips already-indexed files based on content hash
- **Chunking**: Smart text chunking with overlap for better context retrieval

## Prerequisites

- Python 3.10+
- Docker and Docker Compose (for PostgreSQL)
- Anthropic API key (for queries)

## Quick Start

### 1. Start PostgreSQL with pgvector

```bash
docker compose up -d
```

This starts PostgreSQL 16 with pgvector extension pre-installed.

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Import documents

```bash
python rag_tool.py --import-from-dir /path/to/your/docs
```

### 4. Query your knowledge base

```bash
python rag_tool.py \
    --prompt "What is the main purpose of this project?" \
    --anthropic-api-key sk-ant-your-key-here
```

## Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--import-from-dir DIR` | Directory to recursively import documents from | - |
| `--prompt PROMPT` | Query prompt to answer using RAG | - |
| `--anthropic-api-key KEY` | Anthropic API key (or use ANTHROPIC_API_KEY env var) | - |
| `--postgresql-host HOST` | PostgreSQL host | localhost |
| `--postgresql-port PORT` | PostgreSQL port | 5432 |
| `--postgresql-user USER` | PostgreSQL user | postgres |
| `--postgresql-password PASS` | PostgreSQL password | postgres |
| `--postgresql-database DB` | PostgreSQL database name | rag_db |

## Examples

### Import and query in one command

```bash
python rag_tool.py \
    --import-from-dir ./my_codebase \
    --prompt "How do I configure the database connection?" \
    --anthropic-api-key $ANTHROPIC_API_KEY
```

### Use environment variable for API key

```bash
export ANTHROPIC_API_KEY=sk-ant-your-key-here
python rag_tool.py --prompt "Summarize the authentication flow"
```

### Connect to remote PostgreSQL

```bash
python rag_tool.py \
    --postgresql-host db.example.com \
    --postgresql-port 5432 \
    --postgresql-user myuser \
    --postgresql-password mypassword \
    --postgresql-database myrag \
    --import-from-dir ./docs
```

## Supported File Types

The tool imports the following file extensions:

- **Code**: .py, .js, .ts, .java, .c, .cpp, .go, .rs, .rb, .php, .swift, .kt, .scala, etc.
- **Markup**: .html, .css, .xml, .json, .yaml, .yml, .md, .txt
- **Config**: .conf, .ini, .toml, .dockerfile, .tf
- **Data**: .csv, .tsv, .sql, .log

## Database Schema

The tool automatically creates:

1. **Extension**: `vector` (pgvector)
2. **Table**: `documents` with columns:
   - `id`: Primary key
   - `content`: Text chunk content
   - `file_path`: Source file path
   - `file_hash`: SHA-256 hash for deduplication
   - `chunk_index`: Position within the file
   - `embedding`: 384-dimensional vector (all-MiniLM-L6-v2)
   - `created_at`: Timestamp

3. **Indexes**:
   - HNSW index on `embedding` with `vector_cosine_ops` for fast ANN search
   - B-tree index on `file_hash` for deduplication lookups

## How It Works

1. **Ingestion**: Files are chunked (1000 chars with 200 char overlap), embedded using sentence-transformers, and stored in PostgreSQL
2. **Search**: Queries are embedded and compared using cosine similarity via pgvector's `<=>` operator
3. **RAG**: Top-k results are retrieved and passed as context to Claude via AutoGen

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐
│  Documents  │────▶│  Sentence        │────▶│  PostgreSQL │
│  (files)    │     │  Transformers    │     │  + pgvector │
└─────────────┘     │  (embeddings)    │     └─────────────┘
                    └──────────────────┘            │
                                                    │
┌─────────────┐     ┌──────────────────┐            │
│   Query     │────▶│  Vector Search   │◀───────────┘
│   (prompt)  │     │  (cosine sim)    │
└─────────────┘     └──────────────────┘
                            │
                            ▼
                    ┌──────────────────┐
                    │  AutoGen +       │
                    │  Anthropic       │
                    │  (RAG response)  │
                    └──────────────────┘
```

## License

MIT
