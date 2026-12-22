"""
Specimen browsing page -- the main "look up test results" page. Registered
at "/" since this is the page you'll open the dashboard for most often.

Supports being linked to with ?truck=T115&well=W8 (the Parts page does this
when you click a part row) to arrive pre-filtered to that part's specimens;
otherwise shows everything. Column-level filtering/sorting beyond that is
the DataTable's own native filter_action/sort_action -- e.g. typing ">50"
into the strength_mpa column's filter box, or "F" into material_test_type --
rather than bespoke dropdowns for every field, since with ~20 columns that
would be a lot of UI for not much benefit over the table's built-in search.
"""
import dash
from dash import dash_table, html
import dash_bootstrap_components as dbc

from db import fetch_specimens

dash.register_page(__name__, path="/", name="Specimens")

# (column id, display header, optional format)
COLUMNS = [
    ("specimen_code", "Specimen Code"),
    ("truck_number", "Truck"),
    ("well_number", "Well"),
    ("position_number", "Position"),
    ("product_size", "Product Size"),
    ("physical_test_type", "Physical Test"),
    ("material_test_type", "Material Test"),
    ("orientation", "Orientation"),
    ("sample_number", "Sample #"),
    ("thickness_mm", "Thickness (mm)"),
    ("width_mm", "Width (mm)"),
    ("strength_mpa", "Strength (MPa)"),
    ("modulus_mpa", "Modulus (MPa)"),
    ("modulus_regression_mpa", "Modulus, Regression (MPa)"),
    ("fiber_percentage", "Fiber %"),
    ("avg_fiber_length_mm", "Avg Fiber Length (mm)"),
    ("notes", "Notes"),
]


def layout(truck=None, well=None, **kwargs):
    df = fetch_specimens()

    filter_note = None
    if truck:
        df = df[df["truck_number"] == truck]
    if well:
        df = df[df["well_number"] == well]
    if truck or well:
        parts_bits = [b for b in (truck, well) if b]
        filter_note = dbc.Alert(
            [
                f"Showing specimens for {' / '.join(parts_bits)} only. ",
                dash.dcc.Link("Clear filter", href="/"),
            ],
            color="info",
            className="py-2",
        )

    table = dash_table.DataTable(
        id="specimens-table",
        columns=[{"name": header, "id": col} for col, header in COLUMNS],
        # Full df, not just the displayed COLUMNS -- style_data_conditional
        # below needs sample_number_inferred even though it isn't one of the
        # rendered columns; DataTable only renders what's listed in
        # `columns` above, so the extra keys are harmless.
        data=df.to_dict("records"),
        page_size=30,
        sort_action="native",
        filter_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "6px", "fontSize": "0.9rem"},
        style_header={"fontWeight": "bold"},
        style_data_conditional=[
            {
                "if": {"filter_query": "{sample_number_inferred} = 1"},
                "backgroundColor": "#fff8e1",
            },
        ],
    )

    return dbc.Container(
        [
            html.H3("Specimens"),
            html.P(f"{len(df)} specimen(s)", className="text-muted"),
            filter_note if filter_note else html.Div(),
            table,
        ],
        fluid=True,
    )
