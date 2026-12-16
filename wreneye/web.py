"""
Wreneye web UI entry point.

    python -m wreneye.web
    python -m wreneye.web --port 8787
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wreneye React UI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        print(
            "Missing uvicorn/fastapi — run: pip install fastapi uvicorn[standard]",
            file=sys.stderr,
        )
        return 1

    print(f"  Wreneye web → http://{args.host}:{args.port}")
    print("  Dev UI: cd web && npm run dev  (proxies /api + /ws here)")
    uvicorn.run(
        "wreneye.web_api:app",
        host=args.host,
        port=args.port,
        reload=bool(args.reload),
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
