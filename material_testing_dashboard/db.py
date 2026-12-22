"""
Shared, read-only database access for the material testing dashboard.

Opens the SQLite database in read-only mode (mode=ro) at the connection
level -- the dashboard only ever queries data in this first phase (specimen
and part browsing); nothing here writes. A later phase (quarantine
review/edit) will need a separate, explicitly read-write connection for that
one page, kept apart from this module so it's obvious at a glance which code
can modify the database and which can't.
"""
import sqlite3

import pandas as pd

import config


def get_connection():
    # config.get_db_path() checks the MATERIAL_TESTING_DB_PATH env var
    # before config.yaml (see config.py) -- set it to point this app at a
    # scratch/test database without touching the real config file.
    return sqlite3.connect(f"file:{config.get_db_path()}?mode=ro", uri=True)


def fetch_specimens():
    """One row per specimen, joined with its part's product_size. Ordered so
    specimens from the same part/position naturally group together in the
    table."""
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT
                s.specimen_id, s.specimen_code,
                s.truck_number, s.well_number, s.position_number,
                p.product_size,
                s.physical_test_type, s.material_test_type, s.orientation,
                s.sample_number, s.sample_number_inferred,
                s.thickness_mm, s.width_mm, s.strength_mpa, s.modulus_mpa,
                s.modulus_regression_mpa,
                s.fiber_percentage, s.avg_fiber_length_mm,
                s.curve_file_path, s.notes
            FROM specimens s
            LEFT JOIN parts p
                   ON p.truck_number = s.truck_number
                  AND p.well_number = s.well_number
            ORDER BY s.truck_number, s.well_number, s.position_number,
                     s.material_test_type, s.sample_number
            """,
            conn,
        )
    return df


def fetch_parts_summary():
    """One row per part (Truck+Well), with specimen counts and average
    strength/modulus split by material test type (Tensile/Flexural) --
    enough to spot a part that looks off at a glance before drilling into
    its individual specimens."""
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT
                p.truck_number, p.well_number, p.product_size,
                COUNT(s.specimen_id) AS specimen_count,
                SUM(CASE WHEN s.material_test_type = 'T' THEN 1 ELSE 0 END) AS tensile_count,
                SUM(CASE WHEN s.material_test_type = 'F' THEN 1 ELSE 0 END) AS flexural_count,
                ROUND(AVG(CASE WHEN s.material_test_type = 'T' THEN s.strength_mpa END), 2)
                    AS avg_tensile_strength_mpa,
                ROUND(AVG(CASE WHEN s.material_test_type = 'F' THEN s.strength_mpa END), 2)
                    AS avg_flexural_strength_mpa,
                ROUND(AVG(CASE WHEN s.material_test_type = 'T' THEN s.modulus_mpa END), 1)
                    AS avg_tensile_modulus_mpa,
                ROUND(AVG(CASE WHEN s.material_test_type = 'F' THEN s.modulus_mpa END), 1)
                    AS avg_flexural_modulus_mpa
            FROM parts p
            LEFT JOIN specimens s
                   ON s.truck_number = p.truck_number
                  AND s.well_number = p.well_number
            GROUP BY p.truck_number, p.well_number, p.product_size
            ORDER BY p.truck_number, p.well_number
            """,
            conn,
        )
    return df


def fetch_quarantine_count():
    """Just the count, for a small badge on the nav -- the quarantine
    review/edit page itself is a later phase, but a visible count now costs
    nothing and tells you at a glance whether anything's waiting."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM specimen_quarantine WHERE status = 'pending'"
        ).fetchone()
    return row[0] if row else 0
