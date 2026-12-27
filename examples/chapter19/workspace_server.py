"""An offline MCP v2 server. The dictionaries last only for this process."""
from mcp.server import MCPServer

server = MCPServer("classroom")
notes = {"hours.txt": "Main library, Saturday, regular hours: closes at 18:00."}
catalog = {"main": "Main library", "east": "East branch"}
pages = {"https://library.example/hours": notes["hours.txt"]}


@server.tool()
def read_file(name: str) -> str:
    """Read one note from the virtual workspace."""
    if name not in notes:
        raise ValueError("Unknown note")
    return notes[name]


@server.tool()
def write_file(name: str, content: str) -> str:
    """Replace the single scratch note in memory."""
    if name != "draft.txt" or len(content) > 500:
        raise ValueError("Only draft.txt up to 500 characters is writable")
    notes[name] = content
    return "saved"


@server.tool()
def query_database(branch: str) -> str:
    """Look up a branch ID in a fixed catalog."""
    if branch not in catalog:
        raise ValueError("Unknown branch")
    return catalog[branch]


@server.tool()
def http_get(url: str) -> str:
    """Return a saved page without a network request."""
    if url not in pages:
        raise ValueError("No local copy")
    return pages[url]


if __name__ == "__main__":
    server.run()
