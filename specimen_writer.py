"""
Thin, dependency-light wrapper for writing material test results straight into
the material_testing MySQL database, instead of pasting values into the Excel
workbook / Google Sheet by hand.

Usage, once a specimen's properties have been computed:

    from specimen_writer import SpecimenWriter

    writer = SpecimenWriter(host="localhost", user="ryan", password=..., database="material_testing")

    writer.ensure_part(truck_number="T115", well_number="W9", product_size="6038")

    writer.upsert_specimen(
        truck_number="T115", well_number="W9", position_number="P1",
        is_side=True, physical_test_type="P", material_test_type="F",
        orientation="V", sample_number=1, specimen_code="T115W9P1PFV1",
        thickness_mm=3.21, width_mm=25.4,
        strength_mpa=142.6, modulus_mpa=8930.0, modulus_regression_mpa=8905.0,
        chord_strain_start=0.0005, chord_strain_end=0.0025,
        curve_file_path="curves/T115W9P1PFV1.csv",
    )

    writer.close()

insert_specimen()/upsert_specimen() raise mysql.connector.Error (specifically
IntegrityError) if the code fails the database's own code-match or uniqueness
check -- same protection migrate_to_mysql.py relies on. Catch it per-specimen
if you want to log a bad computation and keep processing the rest of the run,
rather than letting one bad specimen stop the batch.
"""
import mysql.connector


_SPECIMEN_FIELDS = [
    "truck_number", "well_number", "position_number", "is_side",
    "physical_test_type", "material_test_type", "orientation", "sample_number",
    "specimen_code", "thickness_mm", "width_mm", "strength_mpa", "modulus_mpa",
    "modulus_regression_mpa", "chord_strain_start", "chord_strain_end",
    "curve_file_path", "fiber_percentage", "avg_fiber_length_mm", "notes",
]


class SpecimenWriter:
    def __init__(self, host, user, password, database, port=3306, autocommit=True):
        self.conn = mysql.connector.connect(
            host=host, port=port, user=user, password=password,
            database=database, autocommit=autocommit,
        )
        self.cur = self.conn.cursor()

    def ensure_part(self, truck_number, well_number, product_size=None):
        """Creates the part if it doesn't exist yet; updates product_size if
        it was previously unknown. Safe to call before every specimen write."""
        self.cur.execute(
            """INSERT INTO parts (truck_number, well_number, product_size)
               VALUES (%s, %s, %s)
               ON DUPLICATE KEY UPDATE
                 product_size = COALESCE(VALUES(product_size), product_size)""",
            (truck_number, well_number, product_size),
        )

    def insert_specimen(self, *, truck_number, well_number, position_number,
                         is_side, physical_test_type, material_test_type,
                         orientation, sample_number, specimen_code,
                         thickness_mm=None, width_mm=None, strength_mpa=None,
                         modulus_mpa=None, modulus_regression_mpa=None,
                         chord_strain_start=None, chord_strain_end=None,
                         curve_file_path=None, fiber_percentage=None,
                         avg_fiber_length_mm=None, notes=None):
        """Plain INSERT -- fails with IntegrityError on a duplicate specimen_code.
        Use this for a first-time bulk load (e.g. migrate_to_mysql.py). For the
        automated ingester, which may see the same specimen again on a
        reprocess, use upsert_specimen() instead."""
        values = dict(locals())
        values.pop("self")
        self.cur.execute(
            f"""INSERT INTO specimens ({", ".join(_SPECIMEN_FIELDS)})
                VALUES ({", ".join(["%s"] * len(_SPECIMEN_FIELDS))})""",
            tuple(values[f] for f in _SPECIMEN_FIELDS),
        )
        return self.cur.lastrowid

    def upsert_specimen(self, *, truck_number, well_number, position_number,
                         is_side, physical_test_type, material_test_type,
                         orientation, sample_number, specimen_code,
                         thickness_mm=None, width_mm=None, strength_mpa=None,
                         modulus_mpa=None, modulus_regression_mpa=None,
                         chord_strain_start=None, chord_strain_end=None,
                         curve_file_path=None, fiber_percentage=None,
                         avg_fiber_length_mm=None, notes=None):
        """INSERT ... ON DUPLICATE KEY UPDATE, keyed on specimen_code. Use this
        for the automated ingester: a first-time run inserts normally, and a
        later reprocess (e.g. with a different chord modulus strain window)
        updates the measured/computed fields on the existing row in place
        rather than erroring on the UNIQUE constraint. truck_number,
        well_number, position_number, physical_test_type, material_test_type,
        orientation and sample_number are the specimen's identity and are
        never changed by the update half of this statement -- only what a
        reprocess could legitimately produce a new value for."""
        values = dict(locals())
        values.pop("self")
        self.cur.execute(
            f"""INSERT INTO specimens ({", ".join(_SPECIMEN_FIELDS)})
                VALUES ({", ".join(["%s"] * len(_SPECIMEN_FIELDS))})
                ON DUPLICATE KEY UPDATE
                  thickness_mm = VALUES(thickness_mm),
                  width_mm = VALUES(width_mm),
                  strength_mpa = VALUES(strength_mpa),
                  modulus_mpa = VALUES(modulus_mpa),
                  modulus_regression_mpa = VALUES(modulus_regression_mpa),
                  chord_strain_start = VALUES(chord_strain_start),
                  chord_strain_end = VALUES(chord_strain_end),
                  curve_file_path = VALUES(curve_file_path)""",
            tuple(values[f] for f in _SPECIMEN_FIELDS),
        )
        return self.cur.lastrowid

    def insert_wall_pull_off(self, *, truck_number, well_number, force_lb=None,
                              temperature_f=None):
        self.cur.execute(
            """INSERT INTO wall_pull_off_tests
                 (truck_number, well_number, force_lb, temperature_f)
               VALUES (%s,%s,%s,%s)""",
            (truck_number, well_number, force_lb, temperature_f),
        )
        return self.cur.lastrowid

    def insert_impact_test(self, table, *, truck_number, well_number,
                            failure_size_in=None, failure_type=None,
                            impact_location=None, impact_energy_j=None,
                            momentum_kg_m_s=None):
        """table is 'pendulum_impact_tests' or 'shuttle_impact_tests'."""
        if table not in ("pendulum_impact_tests", "shuttle_impact_tests"):
            raise ValueError("table must be pendulum_impact_tests or shuttle_impact_tests")
        self.cur.execute(
            f"""INSERT INTO {table}
                  (truck_number, well_number, failure_size_in, failure_type,
                   impact_location, impact_energy_j, momentum_kg_m_s)
                VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (truck_number, well_number, failure_size_in, failure_type,
             impact_location, impact_energy_j, momentum_kg_m_s),
        )
        return self.cur.lastrowid

    # ---- processed_log_files registry (replaces processing_registry.csv) ----

    def log_file_status(self, source_file):
        """Returns (status, attempt_count) for a previously-seen source_file,
        or None if it has never been attempted."""
        self.cur.execute(
            "SELECT status, attempt_count FROM processed_log_files WHERE source_file = %s",
            (source_file,),
        )
        row = self.cur.fetchone()
        return row if row else None

    def mark_log_file_success(self, source_file, test_type, specimen_code):
        self.cur.execute(
            """INSERT INTO processed_log_files
                 (source_file, test_type, specimen_code, status, attempt_count)
               VALUES (%s, %s, %s, 'success', 1)
               ON DUPLICATE KEY UPDATE
                 specimen_code = VALUES(specimen_code),
                 status = 'success',
                 error_message = NULL,
                 attempt_count = attempt_count + 1""",
            (source_file, test_type, specimen_code),
        )

    def mark_log_file_error(self, source_file, test_type, error_message):
        self.cur.execute(
            """INSERT INTO processed_log_files
                 (source_file, test_type, status, error_message, attempt_count)
               VALUES (%s, %s, 'error', %s, 1)
               ON DUPLICATE KEY UPDATE
                 status = 'error',
                 error_message = VALUES(error_message),
                 attempt_count = attempt_count + 1""",
            (source_file, test_type, str(error_message)[:500]),
        )

    def close(self):
        self.cur.close()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
