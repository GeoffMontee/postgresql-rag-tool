#!/usr/bin/env python3
"""
RAG Tool using AutoGen 0.4+ with PostgreSQL/pgvector as vector store.

This tool provides:
- Document ingestion from directories
- Vector-based semantic search using pgvector
- RAG-powered Q&A using Anthropic Claude via AutoGen

Requires: autogen-agentchat>=0.4, autogen-ext[anthropic], psycopg[binary], 
          sentence-transformers, pgvector
"""

import argparse
import asyncio
import hashlib
import os
import sys
from pathlib import Path
from typing import Optional

import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.anthropic import AnthropicChatCompletionClient


# Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions, fast and good quality
EMBEDDING_DIMENSION = 384
CHUNK_SIZE = 1000  # Characters per chunk
CHUNK_OVERLAP = 200
TOP_K_RESULTS = 5

# Supported file extensions for ingestion
SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".hpp",
    ".go", ".rs", ".rb", ".php", ".html", ".css", ".json", ".yaml", ".yml",
    ".xml", ".sql", ".sh", ".bash", ".zsh", ".ps1", ".r", ".scala", ".kt",
    ".swift", ".m", ".mm", ".pl", ".pm", ".lua", ".vim", ".el", ".clj",
    ".ex", ".exs", ".erl", ".hrl", ".hs", ".ml", ".mli", ".fs", ".fsx",
    ".csv", ".tsv", ".log", ".conf", ".ini", ".toml", ".dockerfile", ".tf",
}


class PgVectorStore:
    """PostgreSQL with pgvector for vector storage and similarity search."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        user: str = "postgres",
        password: str = "postgres",
        database: str = "rag_db",
    ):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.conn: Optional[psycopg.Connection] = None
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    def _get_conninfo(self, dbname: Optional[str] = None) -> str:
        """Build connection string."""
        db = dbname if dbname else self.database
        return f"host={self.host} port={self.port} user={self.user} password={self.password} dbname={db}"

    def connect(self) -> None:
        """Connect to PostgreSQL and ensure database/schema exists."""
        # First connect to postgres database to create our database if needed
        try:
            with psycopg.connect(self._get_conninfo("postgres"), autocommit=True) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT 1 FROM pg_database WHERE datname = %s",
                        (self.database,)
                    )
                    if not cur.fetchone():
                        print(f"Creating database '{self.database}'...")
                        cur.execute(f'CREATE DATABASE "{self.database}"')
        except psycopg.Error as e:
            print(f"Warning: Could not check/create database: {e}")

        # Now connect to our database
        self.conn = psycopg.connect(self._get_conninfo())
        
        # Create pgvector extension BEFORE registering the type
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.conn.commit()
        
        # Now register the vector type with psycopg
        register_vector(self.conn)
        
        # Initialize the rest of the schema
        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize the database schema with table and indexes."""
        if not self.conn:
            raise RuntimeError("Not connected to database")

        with self.conn.cursor() as cur:
            # Create documents table with vector embedding column
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    embedding vector({EMBEDDING_DIMENSION}) NOT NULL,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(file_hash, chunk_index)
                )
            """)

            # Create HNSW index for fast approximate nearest neighbor search
            # Using cosine distance (vector_cosine_ops) which works well for text embeddings
            cur.execute("""
                CREATE INDEX IF NOT EXISTS documents_embedding_idx 
                ON documents 
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
            """)

            # Create index on file_hash for deduplication lookups
            cur.execute("""
                CREATE INDEX IF NOT EXISTS documents_file_hash_idx 
                ON documents (file_hash)
            """)

        self.conn.commit()
        print("Database schema initialized successfully.")

    def close(self) -> None:
        """Close database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk)
            start = end - CHUNK_OVERLAP
            if start < 0:
                start = 0
            if end >= len(text):
                break
        return chunks

    def _compute_file_hash(self, content: str, file_path: str) -> str:
        """Compute hash for deduplication."""
        return hashlib.sha256(f"{file_path}:{content}".encode()).hexdigest()

    def _generate_embedding(self, text: str) -> list[float]:
        """Generate embedding vector for text."""
        embedding = self.embedding_model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    def file_exists(self, file_hash: str) -> bool:
        """Check if file has already been indexed."""
        if not self.conn:
            raise RuntimeError("Not connected to database")

        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM documents WHERE file_hash = %s LIMIT 1",
                (file_hash,)
            )
            return cur.fetchone() is not None

    def insert_document(self, file_path: str, content: str) -> int:
        """Insert document chunks into the database. Returns number of chunks inserted."""
        if not self.conn:
            raise RuntimeError("Not connected to database")

        file_hash = self._compute_file_hash(content, file_path)

        # Skip if already indexed
        if self.file_exists(file_hash):
            print(f"  Skipping (already indexed): {file_path}")
            return 0

        chunks = self._chunk_text(content)
        inserted = 0

        with self.conn.cursor() as cur:
            for idx, chunk in enumerate(chunks):
                embedding = self._generate_embedding(chunk)
                try:
                    cur.execute(
                        """
                        INSERT INTO documents (content, file_path, file_hash, chunk_index, embedding)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (file_hash, chunk_index) DO NOTHING
                        """,
                        (chunk, file_path, file_hash, idx, embedding)
                    )
                    inserted += 1
                except psycopg.Error as e:
                    print(f"  Warning: Error inserting chunk {idx}: {e}")

        self.conn.commit()
        return inserted

    def search(self, query: str, top_k: int = TOP_K_RESULTS) -> list[dict]:
        """
        Perform semantic search using cosine similarity.
        
        Uses the <=> operator for cosine distance with the HNSW index.
        Lower distance = higher similarity.
        """
        if not self.conn:
            raise RuntimeError("Not connected to database")

        query_embedding = self._generate_embedding(query)

        with self.conn.cursor() as cur:
            # Use cosine distance operator <=> for similarity search
            # The HNSW index with vector_cosine_ops makes this efficient
            cur.execute(
                """
                SELECT 
                    content, 
                    file_path, 
                    chunk_index,
                    1 - (embedding <=> %s::vector) as similarity
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_embedding, query_embedding, top_k)
            )

            results = []
            for row in cur.fetchall():
                results.append({
                    "content": row[0],
                    "file_path": row[1],
                    "chunk_index": row[2],
                    "similarity": float(row[3]),
                })

            return results

    def get_stats(self) -> dict:
        """Get database statistics."""
        if not self.conn:
            raise RuntimeError("Not connected to database")

        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents")
            total_chunks = cur.fetchone()[0]

            cur.execute("SELECT COUNT(DISTINCT file_path) FROM documents")
            total_files = cur.fetchone()[0]

            return {
                "total_chunks": total_chunks,
                "total_files": total_files,
            }


def import_directory(vector_store: PgVectorStore, directory: str) -> None:
    """Recursively import all supported files from a directory."""
    dir_path = Path(directory)

    if not dir_path.exists():
        print(f"Error: Directory '{directory}' does not exist.")
        sys.exit(1)

    if not dir_path.is_dir():
        print(f"Error: '{directory}' is not a directory.")
        sys.exit(1)

    print(f"Importing files from: {directory}")
    total_files = 0
    total_chunks = 0

    for file_path in dir_path.rglob("*"):
        if not file_path.is_file():
            continue

        # Skip hidden files and common non-text directories
        if any(part.startswith(".") for part in file_path.parts):
            continue
        if any(part in ("node_modules", "__pycache__", "venv", ".venv", "dist", "build") 
               for part in file_path.parts):
            continue

        # Check extension
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            if not content.strip():
                continue

            print(f"  Processing: {file_path}")
            chunks_inserted = vector_store.insert_document(str(file_path), content)
            if chunks_inserted > 0:
                total_files += 1
                total_chunks += chunks_inserted

        except Exception as e:
            print(f"  Warning: Error processing {file_path}: {e}")

    print(f"\nImport complete: {total_files} files, {total_chunks} chunks indexed.")
    stats = vector_store.get_stats()
    print(f"Total in database: {stats['total_files']} files, {stats['total_chunks']} chunks.")


async def run_rag_query(
    vector_store: PgVectorStore,
    prompt: str,
    anthropic_api_key: str,
) -> None:
    """Run a RAG query using AutoGen with Anthropic."""

    # Search for relevant context
    print(f"\nSearching for relevant context...")
    search_results = vector_store.search(prompt, top_k=TOP_K_RESULTS)

    if not search_results:
        print("No relevant documents found in the database.")
        context = "No relevant documents were found in the knowledge base."
    else:
        print(f"Found {len(search_results)} relevant chunks.")
        context_parts = []
        for i, result in enumerate(search_results, 1):
            context_parts.append(
                f"[Source {i}: {result['file_path']} (similarity: {result['similarity']:.3f})]\n"
                f"{result['content']}\n"
            )
        context = "\n---\n".join(context_parts)

    # Build the augmented prompt
    augmented_prompt = f"""You are a helpful assistant that answers questions based on the provided context.
Use the following retrieved documents to help answer the user's question.
If the context doesn't contain relevant information, say so and provide what help you can.

## Retrieved Context:
{context}

## User Question:
{prompt}

Please provide a comprehensive answer based on the context above."""

    # Create Anthropic client using AutoGen 0.4+ API
    model_client = AnthropicChatCompletionClient(
        model="claude-sonnet-4-20250514",
        api_key=anthropic_api_key,
    )

    # Create the assistant agent
    assistant = AssistantAgent(
        name="rag_assistant",
        model_client=model_client,
        system_message=(
            "You are a knowledgeable assistant that helps users by providing accurate, "
            "well-structured answers based on the provided context. Always cite your sources "
            "when referencing specific documents. If the context is insufficient, be honest about it."
        ),
    )

    # Run the query using the agent
    print("\n" + "=" * 60)
    print("RAG Response:")
    print("=" * 60 + "\n")

    # Use Console for streaming output
    await Console(
        assistant.run_stream(task=augmented_prompt)
    )

    # Clean up
    await model_client.close()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="RAG Tool with PostgreSQL/pgvector and AutoGen",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Import documents from a directory
  python rag_tool.py --import-from-dir ./docs --postgresql-password mypassword

  # Query the knowledge base
  python rag_tool.py --prompt "How do I configure the database?" \\
      --anthropic-api-key sk-ant-... --postgresql-password mypassword

  # Both import and query
  python rag_tool.py --import-from-dir ./docs --prompt "Summarize the main concepts" \\
      --anthropic-api-key sk-ant-... --postgresql-password mypassword
        """
    )

    # Actions
    parser.add_argument(
        "--import-from-dir",
        type=str,
        metavar="DIR",
        help="Directory to recursively import documents from"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        metavar="PROMPT",
        help="Query prompt to answer using RAG"
    )

    # API keys
    parser.add_argument(
        "--anthropic-api-key",
        type=str,
        default=os.environ.get("ANTHROPIC_API_KEY"),
        help="Anthropic API key (or set ANTHROPIC_API_KEY env var)"
    )

    # PostgreSQL connection
    parser.add_argument(
        "--postgresql-host",
        type=str,
        default="localhost",
        help="PostgreSQL host (default: localhost)"
    )
    parser.add_argument(
        "--postgresql-port",
        type=int,
        default=5432,
        help="PostgreSQL port (default: 5432)"
    )
    parser.add_argument(
        "--postgresql-user",
        type=str,
        default="postgres",
        help="PostgreSQL user (default: postgres)"
    )
    parser.add_argument(
        "--postgresql-password",
        type=str,
        default="postgres",
        help="PostgreSQL password (default: postgres)"
    )
    parser.add_argument(
        "--postgresql-database",
        type=str,
        default="rag_db",
        help="PostgreSQL database name (default: rag_db)"
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # Validate arguments
    if not args.import_from_dir and not args.prompt:
        print("Error: Please specify --import-from-dir and/or --prompt")
        sys.exit(1)

    if args.prompt and not args.anthropic_api_key:
        print("Error: --anthropic-api-key is required for queries (or set ANTHROPIC_API_KEY)")
        sys.exit(1)

    # Initialize vector store
    vector_store = PgVectorStore(
        host=args.postgresql_host,
        port=args.postgresql_port,
        user=args.postgresql_user,
        password=args.postgresql_password,
        database=args.postgresql_database,
    )

    try:
        print("Connecting to PostgreSQL...")
        vector_store.connect()

        # Import documents if requested
        if args.import_from_dir:
            import_directory(vector_store, args.import_from_dir)

        # Run query if requested
        if args.prompt:
            asyncio.run(run_rag_query(
                vector_store,
                args.prompt,
                args.anthropic_api_key,
            ))

    except psycopg.Error as e:
        print(f"Database error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        vector_store.close()


if __name__ == "__main__":
    main()
