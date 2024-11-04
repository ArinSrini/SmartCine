"""SmartCine v2 entry point.

    python app.py            # http://127.0.0.1:5000
    flask --app app sync     # pull a fuller catalogue from TMDB into the local backend
"""
import os

from smartcine import create_app

app = create_app()


@app.cli.command("sync")
def sync_cmd():
    """Pull trending / new / regional lists from TMDB into the local SQLite backend."""
    from smartcine.sync import sync_lists
    n = sync_lists(app.extensions["smartcine"]["engine"], light=False)
    print(f"synced {n} movies")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", 5000)), debug=os.getenv("FLASK_DEBUG") == "1", threaded=True)
