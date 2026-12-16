
from __future__ import annotations

import argparse

from eoexplain.web.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="EO-Explain web application")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    app = create_app()
    status = app.config["service"].status()
    print(f"EO-Explain ready: {sum(status['triples'].values())} triples, "
          f"{status['supported_types']}/{status['explanation_types']} explanation types supported, "
          f"LLM {'configured: ' + status['llm']['model'] if status['llm']['configured'] else 'not configured (offline mode)'}")
    print(f"Open http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
