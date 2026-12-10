"""MCP server exposing the same tools to any MCP client. Run: python mcp_server.py (stdio)."""
try:
    from mcp.server.mcpserver import MCPServer as Server      # mcp 2.x
except ImportError:
    from mcp.server.fastmcp import FastMCP as Server          # mcp 1.x
from genai.tools import TOOLS

mcp = Server("monsoon-weather")
for fn in TOOLS.values():
    mcp.add_tool(fn)

if __name__ == "__main__":
    mcp.run()
