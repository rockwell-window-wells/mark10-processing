"""
Thin, dependency-light wrapper for writing material test results straight into
the material_testing SQLite database, instead of pasting values into the
Excel workbook / Google Sheet by hand.

Uses Python's built-in sqlite3 module -- nothing to install.

Usage, once a specimen's properties have been computed:

    from specimen_writer import SpecimenWriter

    writer = SpecimenWriter("/home/engineering/material_testing_data/material_testing.db")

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

insert_specimen()/upsert_specimen() raise sqlite3.IntegrityError if the code
fails the database's own code-match or uniqueness check -- same protection
migrate_to_sqlite.py relies on. Catch it per-specimen if you want to log a
bad computation and keep processing the rest of the run, rather than letting
one bad specimen stop the batch.
"""
import sqlite3


_SPECIMEN_FIELDS = [
    "truck_number", "well_number", "position_number", "is_side",
    "physical_test_type", "material_test_type", "orientation", "sample_number",
    "sample_number_inferred", "specimen_code", "thickness_mm", "width_mm",
    "strength_mpa", "modulus_mpa", "modulus_regression_mpa", "chord_strain_start",
    "chord_strain_end", "curve_file_path", "fiber_percentage",
    "avg_fiber_length_mm", "notes",
]


def _to_sqlite_bool(v):
    """SQLite has no native boolean -- store as 0/1/NULL."""
    if v is None:
        return None
    return 1 if v else 0


class SpecimenWriter:
    def __init__(self, db_path, read_only=False):
        """read_only=True opens the database via a SQLite read-only URI
        connection (mode=ro) rather than a normal read-write one -- used by
        ingest_mark10_data.py's --dry-run so it can still look up existing
        specimens (to preview duplicate-code collisions and already-done
        status accurately) while being structurally unable to write,
        regardless of what calling code does. Any write call
        (upsert_specimen, insert_quarantine, mark_log_file_*, etc.) on a
        read_only connection raises sqlite3.OperationalError, so callers
        must still gate write calls on their own dry_run flag -- this is a
        second line of defense, not a substitute for that."""
        if read_only:
            self.conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        else:
            self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.cur = self.conn.cursor()

    def ensure_part(self, truck_number, well_number, product_size=None):
        """Creates the part if it doesn't exist yet; updates product_size if
        it was previously unknown. Safe to call before every specimen write."""
        self.cur.execute(
            """INSERT INTO parts (truck_number, well_number, product_size)
               VALUES (?, ?, ?)
               ON CONFLICT(truck_number, well_number) DO UPDATE SET
                 product_size = COALESCE(excluded.product_size, parts.product_size)""",
            (truck_number, well_number, product_size),
        )
        self.conn.commit()

    def insert_specimen(self, *, truck_number, well_number, position_number,
                         is_side, physical_test_type, material_test_type,
                         orientation, sample_number, specimen_code,
                         sample_number_inferred=False,
                         thickness_mm=None, width_mm=None, strength_mpa=None,
                         modulus_mpa=None, modulus_regression_mpa=None,
                         chord_strain_start=None, chord_strain_end=None,
                         curve_file_path=None, fiber_percentage=None,
                         avg_fiber_length_mm=None, notes=None):
        """Plain INSERT -- fails with IntegrityError on a duplicate specimen_code.
        Use this for a first-time bulk load (e.g. migrate_to_sqlite.py). For the
        automated ingester, which may see the same specimen again on a
        reprocess, use upsert_specimen() instead.

        sample_number_inferred defaults to False -- live Mark 10 data always
        has a literal sample digit in the code, so ingest_mark10_data.py never
        needs to pass this. It's only True for historical rows where
        migrate_to_sqlite.py had to infer the sample number (see the schema
        file's note on sample_number_inferred)."""
        values = dict(locals())
        values.pop("self")
        values["is_side"] = _to_sqlite_bool(values["is_side"])
        values["sample_number_inferred"] = 1 if sample_number_inferred else 0
        self.cur.execute(
            f"""INSERT INTO specimens ({", ".join(_SPECIMEN_FIELDS)})
                VALUES ({", ".join(["?"] * len(_SPECIMEN_FIELDS))})""",
            tuple(values[f] for f in _SPECIMEN_FIELDS),
        )
        self.conn.commit()
        return self.cur.lastrowid

    def upsert_specimen(self, *, truck_number, well_number, position_number,
                         is_side, physical_test_type, material_test_type,
                         orientation, sample_number, specimen_code,
                         sample_number_inferred=False,
                         thickness_mm=None, width_mm=None, strength_mpa=None,
                         modulus_mpa=None, modulus_regression_mpa=None,
                         chord_strain_start=None, chord_strain_end=None,
                         curve_file_path=None, fiber_percentage=None,
                         avg_fiber_length_mm=None, notes=None):
        """INSERT ... ON CONFLICT DO UPDATE, keyed on specimen_code. Use this
        for the automated ingester: a first-time run inserts normally, and a
        later reprocess (e.g. with a different chord modulus strain window)
        updates the measured/computed fields on the existing row in place
        rather than erroring on the UNIQUE constraint. truck_number,
        well_number, position_number, physical_test_type, material_test_type,
        orientation and sample_number are the specimen's identity and are
        never changed by the update half of this statement -- only what a
        reprocess could legitimately produce a new value for.

        sample_number_inferred defaults to False -- see insert_specimen()'s
        docstring; live Mark 10 data never needs to pass this."""
        values = dict(locals())
        values.pop("self")
        values["is_side"] = _to_sqlite_bool(values["is_side"])
        values["sample_number_inferred"] = 1 if sample_number_inferred else 0
        self.cur.execute(
            f"""INSERT INTO specimens ({", ".join(_SPECIMEN_FIELDS)})
                VALUES ({", ".join(["?"] * len(_SPECIMEN_FIELDS))})
                ON CONFLICT(specimen_code) DO UPDATE SET
                  thickness_mm = excluded.thickness_mm,
                  width_mm = excluded.width_mm,
                  strength_mpa = excluded.strength_mpa,
                  modulus_mpa = excluded.modulus_mpa,
                  modulus_regression_mpa = excluded.modulus_regression_mpa,
                  chord_strain_start = excluded.chord_strain_start,
                  chord_strain_end = excluded.chord_strain_end,
                  curve_file_path = excluded.curve_file_path""",
            tuple(values[f] for f in _SPECIMEN_FIELDS),
        )
        self.conn.commit()
        return self.cur.lastrowid

    def fetch_specimen_by_code(self, specimen_code):
        """Returns a dict of the existing row's thickness_mm/width_mm/
        strength_mpa/modulus_mpa/sample_number (enough for
        specimen_code.properties_equal()), or None if no specimen with this
        code exists yet. Used by the live ingester to detect when an
        incoming file's computed code collides with something already in the
        database, before deciding whether to upsert, auto-renumber, or
        quarantine."""
        self.cur.execute(
            """SELECT thickness_mm, width_mm, strength_mpa, modulus_mpa, sample_number
                 FROM specimens WHERE specimen_code = ?""",
            (specimen_code,),
        )
        row = self.cur.fetchone()
        if row is None:
            return None
        return {
            "thickness_mm": row[0], "width_mm": row[1],
            "strength_mpa": row[2], "modulus_mpa": row[3],
            "sample_number": row[4],
        }

    def fetch_taken_sample_numbers(self, truck_number, well_number, position_number,
                                    physical_test_type, material_test_type, orientation):
        """Returns the set of sample_number values already present in the
        database for this specimen identity (Truck+Well+Position+
        PhysicalTestType+MaterialTestType+Orientation, excluding Sample
        Number) -- mirrors migrate_to_sqlite.py's specimen_identity_key().
        Used to decide whether an auto-renumber (1<->2) is safe, i.e. the
        sibling slot is actually free."""
        self.cur.execute(
            """SELECT sample_number FROM specimens
                 WHERE truck_number = ? AND well_number = ? AND position_number = ?
                   AND physical_test_type = ? AND material_test_type = ? AND orientation = ?""",
            (truck_number, well_number, position_number,
             physical_test_type, material_test_type, orientation),
        )
        return {row[0] for row in self.cur.fetchall()}

    def insert_quarantine(self, *, source_file, issue, likely_cause, raw_specimen_code,
                           truck_number, well_number, position_number, physical_test_type,
                           material_test_type, orientation, sample_number,
                           thickness_mm=None, width_mm=None, strength_mpa=None, modulus_mpa=None):
        """Records a specimen the live ingester couldn't safely write --
        same table and shape migrate_to_sqlite.py uses for the historical
        load's unresolved rows, but keyed by source_file (a Mark 10
        .log.csv filename) rather than a spreadsheet row number. Appends
        rather than replaces: unlike migrate_to_sqlite.py's one-shot
        DELETE-and-rebuild, live ingestion runs repeatedly over time, so
        each run's quarantined specimens accumulate here for review rather
        than being wiped by the next run."""
        self.cur.execute(
            """INSERT INTO specimen_quarantine
                 (source_file, issue, likely_cause, raw_specimen_code,
                  truck_number, well_number, position_number, physical_test_type,
                  material_test_type, orientation, sample_number,
                  thickness_mm, width_mm, strength_mpa, modulus_mpa)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (source_file, issue, likely_cause, raw_specimen_code,
             truck_number, well_number, position_number, physical_test_type,
             material_test_type, orientation, sample_number,
             thickness_mm, width_mm, strength_mpa, modulus_mpa),
        )
        self.conn.commit()
        return self.cur.lastrowid

    def insert_wall_pull_off(self, *, truck_number, well_number, force_lb=None,
                              temperature_f=None):
        self.cur.execute(
            """INSERT INTO wall_pull_off_tests
                 (truck_number, well_number, force_lb, temperature_f)
               VALUES (?,?,?,?)""",
            (truck_number, well_number, force_lb, temperature_f),
        )
        self.conn.commit()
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
                VALUES (?,?,?,?,?,?,?)""",
            (truck_number, well_number, failure_size_in, failure_type,
             impact_location, impact_energy_j, momentum_kg_m_s),
        )
        self.conn.commit()
        return self.cur.lastrowid

    # ---- tank tests (physical_test_type 'T') ----

    def insert_tank_test(self, *, test_date=None, notes=None):
        """Creates the header row for one tank test event. Returns its
        tank_test_id -- pass that into insert_tank_test_part() and
        insert_tank_test_deflection() below."""
        self.cur.execute(
            "INSERT INTO tank_tests (test_date, notes) VALUES (?, ?)",
            (test_date, notes),
        )
        self.conn.commit()
        return self.cur.lastrowid

    def insert_tank_test_part(self, tank_test_id, truck_number, well_number):
        """Registers one of the (variable-number) parts involved in a tank
        test. Call once per part before logging any deflection points on it --
        a deflection point can only reference a part that's been added here."""
        self.cur.execute(
            """INSERT INTO tank_test_parts (tank_test_id, truck_number, well_number)
               VALUES (?, ?, ?)""",
            (tank_test_id, truck_number, well_number),
        )
        self.conn.commit()

    def insert_tank_test_deflection(self, *, tank_test_id, truck_number, well_number,
                                     location_description=None, pressure_psi=None,
                                     deflection_before_in=None, deflection_after_in=None,
                                     specimen_id=None):
        """One measured point. truck_number/well_number must already be
        registered for this tank_test_id via insert_tank_test_part().
        displacement_in is computed by the database from the before/after
        readings -- don't pass it in."""
        self.cur.execute(
            """INSERT INTO tank_test_deflections
                 (tank_test_id, truck_number, well_number, location_description,
                  pressure_psi, deflection_before_in, deflection_after_in, specimen_id)
               VALUES (?,?,?,?,?,?,?,?)""",
            (tank_test_id, truck_number, well_number, location_description,
             pressure_psi, deflection_before_in, deflection_after_in, specimen_id),
        )
        self.conn.commit()
        return self.cur.lastrowid

    # ---- processed_log_files registry (replaces processing_registry.csv) ----

    def log_file_status(self, source_file):
        """Returns (status, attempt_count) for a previously-seen source_file,
        or None if it has never been attempted."""
        self.cur.execute(
            "SELECT status, attempt_count FROM processed_log_files WHERE source_file = ?",
            (source_file,),
        )
        row = self.cur.fetchone()
        return tuple(row) if row else None

    def mark_log_file_success(self, source_file, test_type, specimen_code):
        self.cur.execute(
            """INSERT INTO processed_log_files
                 (source_file, test_type, specimen_code, status, attempt_count, processed_at)
               VALUES (?, ?, ?, 'success', 1, CURRENT_TIMESTAMP)
               ON CONFLICT(source_file) DO UPDATE SET
                 specimen_code = excluded.specimen_code,
                 status = 'success',
                 error_message = NULL,
                 attempt_count = attempt_count + 1,
                 processed_at = CURRENT_TIMESTAMP""",
            (source_file, test_type, specimen_code),
        )
        self.conn.commit()

    def mark_log_file_error(self, source_file, test_type, error_message):
        self.cur.execute(
            """INSERT INTO processed_log_files
                 (source_file, test_type, status, error_message, attempt_count, processed_at)
               VALUES (?, ?, 'error', ?, 1, CURRENT_TIMESTAMP)
               ON CONFLICT(source_file) DO UPDATE SET
                 status = 'error',
                 error_message = excluded.error_message,
                 attempt_count = attempt_count + 1,
                 processed_at = CURRENT_TIMESTAMP""",
            (source_file, test_type, str(error_message)[:500]),
        )
        self.conn.commit()

    def close(self):
        self.cur.close()
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
