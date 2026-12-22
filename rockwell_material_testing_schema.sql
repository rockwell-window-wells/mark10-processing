-- ============================================================================
-- RockWell Material Testing Database (SQLite)
-- Replaces: Material_Testing_Unified_Results.xlsx
--   Raw Data              -> specimens
--   Repeatability Testing -> replaced by v_specimen_first_match + a query (no storage needed)
--   Wall Pull Off         -> parts + wall_pull_off_tests (+ join queries for material props)
--   Pendulum Impact       -> parts + pendulum_impact_tests
--   Shuttle Impact        -> parts + shuttle_impact_tests
--
-- Requires SQLite 3.31+ (generated columns). Modern Ubuntu ships this by
-- default; check with `sqlite3 --version`.
--
-- Load with:
--   sqlite3 /home/engineering/material_testing/material_testing.db < rockwell_material_testing_schema.sql
--
-- Foreign keys are OFF by default in SQLite for every new connection -- any
-- code that writes to this database (specimen_writer.py included) must run
-- `PRAGMA foreign_keys = ON;` once per connection, or the fk_specimen_part-
-- style constraints below are silently not enforced.
-- ============================================================================

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;  -- lets the dashboard read while the ingester writes

-- ----------------------------------------------------------------------------
-- PARTS: one row per physical part (a specific Well cast on a specific Truck)
-- Replaces the "Truck Number / Well Number / Product Size" columns that were
-- repeated across every association tab.
-- ----------------------------------------------------------------------------
CREATE TABLE parts (
    truck_number    TEXT NOT NULL,
    well_number     TEXT NOT NULL,
    product_size    TEXT,                 -- was "Product Size" / "Part Size"
    created_at      TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (truck_number, well_number)
);

-- ----------------------------------------------------------------------------
-- SPECIMENS: one row per specimen. Replaces the "Raw Data" tab.
--
-- Validation that used to live in two manually-inspected formula columns is
-- now enforced by the database itself:
--   - "Specimen Code Check" (=IF(K2=A2,1,0))   -> CHECK constraint (insert
--     fails outright if the code doesn't match its components, instead of
--     silently writing a 0 you have to notice later)
--   - "Specimen Unique Check" (=COUNTIF(...))  -> UNIQUE constraint (insert
--     fails outright on a duplicate code)
-- ----------------------------------------------------------------------------
CREATE TABLE specimens (
    specimen_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    truck_number        TEXT    NOT NULL,
    well_number         TEXT    NOT NULL,
    position_number     TEXT    NOT NULL,   -- 'P1'..'P6' etc.
    is_side             INTEGER,            -- 0/1/NULL; drives weighted-avg formulas below
    physical_test_type  TEXT    NOT NULL,   -- 'P' Pull-off / 'I' Impact / 'T' (new) / future codes
    material_test_type  TEXT    NOT NULL,   -- 'F' Flexural / 'T' Tensile
    orientation         TEXT    NOT NULL,   -- 'V' / 'H'
    sample_number       INTEGER NOT NULL,   -- always 1 or 2

    specimen_code       TEXT    NOT NULL,   -- as entered (was "Raw Specimen Code")

    -- Replaces the "Specimen Code" concat column + "Specimen Code Check" formula
    specimen_code_check TEXT GENERATED ALWAYS AS (
        truck_number || well_number || position_number ||
        physical_test_type || material_test_type || orientation || sample_number
    ) STORED,

    thickness_mm            REAL,
    width_mm                 REAL,
    strength_mpa               REAL,
    modulus_mpa                 REAL,  -- chord modulus (the canonical value)
    modulus_regression_mpa       REAL,  -- OLS-fit modulus over the same window, for cross-check
    chord_strain_start             REAL,  -- strain window used for the modulus above (traceability)
    chord_strain_end                 REAL,
    curve_file_path                    TEXT,  -- path to the saved stress-strain CSV, if kept
    fiber_percentage                     REAL,  -- usually entered later by hand (burn-off test)
    avg_fiber_length_mm                    REAL,  -- usually entered later by hand
    notes                                     TEXT,

    UNIQUE (specimen_code),
    CHECK (specimen_code = specimen_code_check),
    CHECK (sample_number IN (1, 2)),
    FOREIGN KEY (truck_number, well_number) REFERENCES parts (truck_number, well_number)
);

CREATE INDEX idx_lookup ON specimens (
    truck_number, well_number, position_number,
    physical_test_type, material_test_type, orientation
);

-- ----------------------------------------------------------------------------
-- Per-physical-test result tables: only the values actually measured for
-- that test. No P1..P6 lookup columns -- those are computed on demand
-- (see the view + example queries below), so this never needs new columns
-- if you add a 7th position or a new orientation.
-- ----------------------------------------------------------------------------
CREATE TABLE wall_pull_off_tests (
    test_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    truck_number    TEXT NOT NULL,
    well_number     TEXT NOT NULL,
    force_lb        REAL,
    temperature_f   REAL,
    test_date       TEXT,
    FOREIGN KEY (truck_number, well_number) REFERENCES parts (truck_number, well_number)
);

CREATE TABLE pendulum_impact_tests (
    test_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    truck_number      TEXT NOT NULL,
    well_number       TEXT NOT NULL,
    failure_size_in   REAL,
    failure_type      TEXT,
    impact_location    TEXT,
    impact_energy_j     REAL,
    momentum_kg_m_s       REAL,
    test_date               TEXT,
    FOREIGN KEY (truck_number, well_number) REFERENCES parts (truck_number, well_number)
);

CREATE TABLE shuttle_impact_tests (
    test_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    truck_number      TEXT NOT NULL,
    well_number       TEXT NOT NULL,
    failure_size_in   REAL,
    failure_type      TEXT,
    impact_location    TEXT,
    impact_energy_j     REAL,
    momentum_kg_m_s       REAL,
    test_date               TEXT,
    FOREIGN KEY (truck_number, well_number) REFERENCES parts (truck_number, well_number)
);

-- ----------------------------------------------------------------------------
-- Tracks which Mark 10 .log.csv files have been ingested by the automated
-- pipeline. Replaces processing_registry.csv. attempt_count lets the ingester
-- give up on a permanently-broken file after a few tries instead of retrying
-- it forever, while still surfacing it (status='error') for you to look at.
-- ----------------------------------------------------------------------------
CREATE TABLE processed_log_files (
    source_file     TEXT NOT NULL PRIMARY KEY,  -- basename of the .log.csv file
    test_type       TEXT NOT NULL,               -- 'tensile' or 'flexural'
    specimen_code   TEXT,                        -- NULL if parsing/matching failed
    status          TEXT NOT NULL,               -- 'success' or 'error'
    error_message   TEXT,
    attempt_count   INTEGER NOT NULL DEFAULT 1,
    processed_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- processed_at doesn't auto-update "ON UPDATE" the way MySQL does; the app
-- sets it explicitly on every upsert instead (see specimen_writer.py).

-- ----------------------------------------------------------------------------
-- Replaces every INDEX/MATCH in the association tabs. Picks the same row
-- Excel's MATCH() would have found first (lowest specimen_id, i.e. original
-- entry order) for each Truck+Well+Position+TestType+MaterialType+Orientation
-- combination -- replicating the existing "first match, ignore Sample Number"
-- behavior exactly, as you asked.
-- ----------------------------------------------------------------------------
CREATE VIEW v_specimen_first_match AS
SELECT s.*
FROM specimens s
JOIN (
    SELECT truck_number, well_number, position_number,
           physical_test_type, material_test_type, orientation,
           MIN(specimen_id) AS specimen_id
    FROM specimens
    GROUP BY truck_number, well_number, position_number,
             physical_test_type, material_test_type, orientation
) fm ON s.specimen_id = fm.specimen_id;

-- ============================================================================
-- Example queries replacing the old wide lookup columns
-- (these are queries, not stored columns -- run them, or wrap in a view,
--  whenever you need the report; they always reflect current Raw Data)
-- ============================================================================

-- "Avg Flexural Modulus - V (MPa)" / "Avg Flexural Strength - V (MPa)"
-- for every part, Pull-off specimens:
--
-- SELECT truck_number, well_number,
--        AVG(modulus_mpa) AS avg_flexural_modulus_v,
--        AVG(strength_mpa) AS avg_flexural_strength_v
-- FROM v_specimen_first_match
-- WHERE physical_test_type = 'P' AND material_test_type = 'F' AND orientation = 'V'
-- GROUP BY truck_number, well_number;

-- "Wt Avg Flexural Modulus - V (MPa) RW" (2/3 sides + 1/3 center), driven by
-- the is_side flag instead of hardcoded position-letter columns -- so it
-- keeps working even if you add a 7th or 8th position later:
--
-- SELECT truck_number, well_number,
--        (2.0/3) * AVG(CASE WHEN is_side = 1 THEN modulus_mpa END)
--      + (1.0/3) * AVG(CASE WHEN is_side = 0 THEN modulus_mpa END)
--          AS wt_avg_flexural_modulus_v
-- FROM v_specimen_first_match
-- WHERE physical_test_type = 'P' AND material_test_type = 'F' AND orientation = 'V'
-- GROUP BY truck_number, well_number;

-- Repeatability check (was the "Repeatability Testing" tab): Sample 1 vs
-- Sample 2 for a given combo, with % difference:
--
-- SELECT s1.truck_number, s1.well_number, s1.position_number,
--        s1.physical_test_type, s1.material_test_type, s1.orientation,
--        s1.strength_mpa AS sample1_strength, s2.strength_mpa AS sample2_strength,
--        (s1.strength_mpa - s2.strength_mpa) AS strength_diff,
--        (s1.strength_mpa - s2.strength_mpa) / NULLIF(s1.strength_mpa, 0) AS strength_pct_diff
-- FROM specimens s1
-- JOIN specimens s2
--   ON s1.truck_number = s2.truck_number AND s1.well_number = s2.well_number
--  AND s1.position_number = s2.position_number
--  AND s1.physical_test_type = s2.physical_test_type
--  AND s1.material_test_type = s2.material_test_type
--  AND s1.orientation = s2.orientation
--  AND s1.sample_number = 1 AND s2.sample_number = 2;
