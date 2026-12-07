"""SmartCine v2 entry point.

    python app.py            # http://127.0.0.1:5000
    flask --app app sync           # pull this week's lists from TMDB into the local backend
    flask --app app sync --deep    # full historical catalogue (all Indian languages since 1950 + English)
    flask --app app refresh        # run the monthly "new releases" refresh now
"""
import os

import click

from smartcine import create_app

app = create_app()


@app.cli.command("sync")
@click.option("--deep", is_flag=True, help="Full historical catalogue: all Indian-language films since 1950 + well-known English films.")
@click.option("--since", default=1950, show_default=True, help="First release year for --deep.")
def sync_cmd(deep, since):
    """Pull movies from TMDB into the local SQLite backend (and embed them for semantic search)."""
    from smartcine.sync import sync_deep, sync_lists
    engine = app.extensions["smartcine"]["engine"]
    n = sync_lists(engine, light=False)
    print(f"synced {n} current movies")
    if deep:
        sync_deep(engine, since=since)
    engine.catalog.wait()


@app.cli.command("refresh")
def refresh_cmd():
    """Run the monthly refresh now: new + upcoming releases in every language, current lists."""
    from smartcine.scheduler import refresh_month
    engine = app.extensions["smartcine"]["engine"]
    print(refresh_month(engine))
    engine.catalog.wait()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", 5000)), debug=os.getenv("FLASK_DEBUG") == "1", threaded=True)
