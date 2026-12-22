"""
Part-level summary page -- one row per Truck+Well, with specimen counts and
average strength/modulus split by test type, so an outlier part is visible
at a glance before drilling into its individual specimens. Clicking a row
navigates to the Specimens page pre-filtered to that part
(/?truck=...&well=...).
"""
import dash
from dash import dash_table, html, dcc, callback, Input, Output, State
import dash_bootstrap_components as dbc

from db import fetch_parts_summary

dash.register_page(__name__, path="/parts", name="Parts")

COLUMNS = [
    ("truck_number", "Truck"),
    ("well_number", "Well"),
    ("product_size", "Product Size"),
    ("specimen_count", "Total Specimens"),
    ("tensile_count", "Tensile #"),
    ("flexural_count", "Flexural #"),
    ("avg_tensile_strength_mpa", "Avg Tensile Strength (MPa)"),
    ("avg_tensile_modulus_mpa", "Avg Tensile Modulus (MPa)"),
    ("avg_flexural_strength_mpa", "Avg Flexural Strength (MPa)"),
    ("avg_flexural_modulus_mpa", "Avg Flexural Modulus (MPa)"),
]


def layout(**kwargs):
    df = fetch_parts_summary()

    table = dash_table.DataTable(
        id="parts-table",
        columns=[{"name": header, "id": col} for col, header in COLUMNS],
        data=df.to_dict("records"),
        page_size=30,
        sort_action="native",
        filter_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "6px", "fontSize": "0.9rem"},
        style_header={"fontWeight": "bold"},
        style_data_conditional=[
            {
                "if": {"filter_query": "{specimen_count} = 0"},
                "backgroundColor": "#ffebee",
            },
        ],
    )

    return dbc.Container(
        [
            html.H3("Parts"),
            html.P(
                f"{len(df)} part(s) -- click a row to see its specimens",
                className="text-muted",
            ),
            table,
            dcc.Location(id="parts-redirect", refresh=True),
        ],
        fluid=True,
    )


@callback(
    Output("parts-redirect", "href"),
    Input("parts-table", "active_cell"),
    State("parts-table", "data"),
    prevent_initial_call=True,
)
def go_to_specimens(active_cell, data):
    if not active_cell:
        raise dash.exceptions.PreventUpdate
    row = data[active_cell["row"]]
    return f"/?truck={row['truck_number']}&well={row['well_number']}"
