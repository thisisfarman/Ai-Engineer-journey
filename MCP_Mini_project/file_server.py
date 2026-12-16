
from pathlib import Path

from mcp.server import MCPServer

mcp = MCPServer("Personal File Manager")

WORKSPACE = Path(__file__).parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)


def get_safe_path(relative_path: str) -> Path:
    path = (WORKSPACE / relative_path).resolve()

    try:
        path.relative_to(WORKSPACE.resolve())
    except ValueError:
        raise ValueError("Access outside workspace is not allowed")

    return path


@mcp.tool()
def list_files() -> list[str]:
    """List all files available in the workspace."""

    files = []

    for path in WORKSPACE.rglob("*"):
        if path.is_file():
            files.append(str(path.relative_to(WORKSPACE)))

    return files


@mcp.tool()
def read_file(filename: str) -> str:
    """Read the contents of a file in the workspace."""

    path = get_safe_path(filename)

    if not path.is_file():
        raise FileNotFoundError("File does not exist")

    if path.stat().st_size > 1_000_000:
        raise ValueError("File is too large to read")

    return path.read_text(encoding="utf-8")


@mcp.tool()
def search_files(keyword: str) -> list[str]:
    """Search for a keyword inside text files in the workspace."""

    matches = []

    for path in WORKSPACE.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in [".txt", ".md", ".py"]:
            continue

        if path.stat().st_size > 1_000_000:
            continue

        content = path.read_text(encoding="utf-8")

        if keyword.lower() in content.lower():
            matches.append(str(path.relative_to(WORKSPACE)))

    return matches


@mcp.tool()
def create_note(filename: str, content: str) -> str:
    """Create a new text or Markdown note in the workspace."""

    if Path(filename).name != filename:
        raise ValueError("Only filenames without directory paths are allowed")

    if Path(filename).suffix.lower() not in [".txt", ".md"]:
        raise ValueError("Only .txt and .md files are allowed")

    path = get_safe_path(filename)

    if path.exists():
        raise FileExistsError("File already exists")

    path.write_text(content, encoding="utf-8")

    return f"Successfully created {filename}"


@mcp.resource("workspace://guide")
def workspace_guide() -> str:
    """Provide information about how to use the workspace."""

    return """
    Personal File Workspace

    Available operations:
    1. List files
    2. Read files
    3. Search file contents
    4. Create notes

    All operations are restricted to the workspace directory.
    """


@mcp.prompt()
def summarize_file(text: str) -> str:
    """Create a reusable prompt for summarizing file contents."""

    return f"""
    Summarize the following file content.

    Explain:
    1. Main idea
    2. Important points
    3. Key takeaways

    File content:
    {text}
    """


if __name__ == "__main__":
    mcp.run()
