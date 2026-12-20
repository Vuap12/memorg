#!/usr/bin/env python3
"""
CLI entry point for the Memorg MCP server.
"""
import argparse
import logging
import sys
from dotenv import load_dotenv

from memorg._env import LOG_LEVELS, db_path_from_env, log_level_from_env
from memorg.mcp.server import MemorgMCP


def main():
    """Main entry point for the Memorg MCP server CLI."""
    # Load .env first, so that MEMORG_* variables defined there become the
    # defaults of the flags below. Explicit flags still win.
    load_dotenv()

    parser = argparse.ArgumentParser(description="Memorg MCP Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse"),
        default="stdio",
        help="MCP transport to use (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind the server to when --transport sse (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=3000,
        help="Port to bind the server to when --transport sse (default: 3000)",
    )
    parser.add_argument(
        "--db-path",
        default=db_path_from_env(),
        help="Path to the database file (default: $MEMORG_DB_PATH or memorg.db)",
    )
    parser.add_argument(
        "--log-level",
        default=log_level_from_env(),
        choices=LOG_LEVELS,
        help="Logging level (default: $MEMORG_LOG_LEVEL or INFO)",
    )

    args = parser.parse_args()

    # Configure logging to stderr so stdout stays reserved for JSON-RPC in stdio mode
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stderr,
        force=True,
    )

    # Create and run the MCP server
    mcp_server = MemorgMCP(db_path=args.db_path)

    if args.transport == "sse":
        print(f"Starting Memorg MCP server (sse) on {args.host}:{args.port}", file=sys.stderr)
    else:
        print("Starting Memorg MCP server (stdio)", file=sys.stderr)
    print(f"Database path: {args.db_path}", file=sys.stderr)
    print(f"Log level: {args.log_level}", file=sys.stderr)

    try:
        mcp_server.run(transport=args.transport, host=args.host, port=args.port)
    except KeyboardInterrupt:
        print("\nShutting down Memorg MCP server...", file=sys.stderr)
    except Exception as e:
        print(f"Error running Memorg MCP server: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
