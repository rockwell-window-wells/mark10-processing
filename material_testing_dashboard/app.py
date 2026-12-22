"""
RockWell material testing dashboard -- standalone Dash app, separate from
the existing production-data-tool app (confirmed 2026-12-22: runs as its own
process/port rather than as pages inside that app).

Phase 1 (this file): specimen and part browsing. The quarantine review/edit
page, report export, and custom analysis views are later phases -- the nav
bar below has room for them but only lists what's actually built.

Run with:
    python app.py
Port defaults to dashboard.port in config.yaml (see config.py) -- set the
DASH_PORT environment variable to override for one run without touching the
config file (e.g. if it collides with the production-data-tool app's port).

Set MATERIAL_TESTING_DB_PATH to point at a database other than the one in
config.yaml -- useful for local testing against a copy, without needing a
whole separate config file.
"""
import os

import dash
import dash_bootstrap_components as dbc
from dash import html

import config
from db import fetch_quarantine_count

app = dash.Dash(
    __name__,
    use_pages=True,
    pages_folder="pages",
    external_stylesheets=[dbc.themes.FLATLY],
    suppress_callback_exceptions=True,
    title="Material Testing",
)
server = app.server  # exposed for gunicorn/systemd later, if you want it


def make_navbar():
    # Recomputed on every app start (not per-request) -- fine for a count
    # that only changes when a cron ingestion run quarantines something new,
    # not something a user is watching in real time.
    try:
        quarantine_count = fetch_quarantine_count()
    except Exception:
        quarantine_count = None  # database not reachable yet -- don't crash the navbar over it

    quarantine_label = "Quarantine (not yet built)"
    if quarantine_count is not None:
        quarantine_label = f"Quarantine (not yet built -- {quarantine_count} pending)"

    return dbc.NavbarSimple(
        children=[
            dbc.NavLink("Specimens", href="/", active="exact"),
            dbc.NavLink("Parts", href="/parts", active="exact"),
            dbc.NavLink(quarantine_label, href="#", disabled=True, className="text-muted"),
        ],
        brand="RockWell Material Testing",
        color="dark",
        dark=True,
        className="mb-3",
    )


app.layout = html.Div([
    make_navbar(),
    dbc.Container(dash.page_container, fluid=True),
])


if __name__ == "__main__":
    port = int(os.environ.get("DASH_PORT", config.get_dashboard_port()))
    app.run(host="0.0.0.0", port=port, debug=False)
