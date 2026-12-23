"""Start the HTTP API:  python -m harness"""

from __future__ import annotations

import sys

from harness.app import create_app
from harness.server import create_server


def main() -> int:
    app = create_app()
    server = create_server(app.harness, port=app.config.port)
    sys.stdout.write(f"st_engineer harness listening on http://127.0.0.1:{server.server_address[1]}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
