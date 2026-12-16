
import sqlite3
from pathlib import Path
from mcp.server import MCPServer

mcp = MCPServer("Company Database Server")

DB_PATH = Path(__file__).parent / "company.db"


def get_connection():
    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found. Run setup_database.py first.")

    return sqlite3.connect(
        f"{DB_PATH.as_uri()}?mode=ro",
        uri=True
    )


@mcp.tool()
def list_tables() -> list[str]:
    with get_connection() as connection:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
        """)

        return [row[0] for row in cursor.fetchall()]


@mcp.tool()
def get_table_schema(table_name: str) -> list[dict]:
    with get_connection() as connection:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = ?
        """, (table_name,))

        if cursor.fetchone() is None:
            raise ValueError("Table does not exist")

        safe_name = table_name.replace('"', '""')
        cursor.execute(f'PRAGMA table_info("{safe_name}")')

        return [
            {
                "column": row[1],
                "type": row[2],
                "primary_key": bool(row[5])
            }
            for row in cursor.fetchall()
        ]


@mcp.tool()
def execute_read_query(query: str) -> list[dict]:
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError("Query cannot be empty")

    first_word = cleaned_query.split(maxsplit=1)[0].upper()

    if first_word not in ["SELECT", "WITH"]:
        raise ValueError("Only SELECT queries are allowed")

    with get_connection() as connection:
        connection.row_factory = sqlite3.Row
        cursor = connection.cursor()
        cursor.execute(cleaned_query)

        return [dict(row) for row in cursor.fetchall()]


if __name__ == "__main__":
    mcp.run()
