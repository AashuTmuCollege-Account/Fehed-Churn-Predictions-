"""Entry point to bootstrap models/database and launch the Churn Intelligence server."""

import os

from app.server import app, bootstrap


if __name__ == "__main__":
    bootstrap()
    port = int(os.environ.get("PORT", 5050))
    print(f"Starting Customer Churn Intelligence at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
