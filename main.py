"""CLI entrypoint for the API routing system."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.routing.router import ApiRouter


def interactive() -> None:
    """Interactive REPL for routing queries."""
    router = ApiRouter()
    router.initialize()

    print("\nAPI Router ready. Type a query (or 'quit' to exit).\n")
    while True:
        try:
            query = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() in ("quit", "exit", "q"):
            break
        result = router.route_query(query)
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        print()


def single(query: str) -> None:
    """Route a single query and print the result."""
    router = ApiRouter()
    router.initialize()
    result = router.route_query(query)
    print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        single(" ".join(sys.argv[1:]))
    else:
        interactive()
