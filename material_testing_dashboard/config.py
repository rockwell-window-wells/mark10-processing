"""
Shared config-file loader for the whole material testing toolchain --
migration, live ingestion, manual editing, and the dashboard. Replaces the
hardcoded /home/engineering/... defaults that used to be scattered across
every script's argparse defaults with one config.yaml file: moving to a
different machine, or just reorganizing folders, means editing one file
instead of five.

Looked up, in order:
  1. the MATERIAL_TESTING_CONFIG environment variable, if set
  2. /home/engineering/material_testing_config.yaml (the default location)

This exact file is duplicated (not imported across a package boundary) into
both the mark10-processing scripts' directory and the dashboard app's
directory -- they're two independently-run projects (confirmed 2026-12-22:
the dashboard is a standalone app, not pages inside anything else), and this
module is small enough that two copies pointed at the same config.yaml is
simpler than real cross-project packaging. If you ever do merge them into
one package, this is the file to de-duplicate first.
"""
import os
import sys

import yaml

DEFAULT_CONFIG_PATH = "/home/engineering/material_testing_config.yaml"

_cached_config = None


def config_path():
    return os.environ.get("MATERIAL_TESTING_CONFIG", DEFAULT_CONFIG_PATH)


def load_config():
    """Loads and caches the config file's parsed contents. Fails loudly (not
    with a bare KeyError/FileNotFoundError deep inside some unrelated
    function) if the file is missing -- the whole point of this module is
    that these paths live in exactly one place, so a missing config file
    should stop you immediately with a clear fix, not fall back to some
    other guessed default."""
    global _cached_config
    if _cached_config is not None:
        return _cached_config
    path = config_path()
    if not os.path.isfile(path):
        sys.exit(
            f"Config file not found: {path}\n"
            f"Set the MATERIAL_TESTING_CONFIG environment variable to point "
            f"at your config.yaml, or create one at the default location "
            f"above (see material_testing_config.yaml for the expected "
            f"format)."
        )
    with open(path) as f:
        _cached_config = yaml.safe_load(f) or {}
    return _cached_config


def _get(*keys, default=None, required=True):
    cfg = load_config()
    node = cfg
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            if required and default is None:
                sys.exit(
                    f"Missing config key '{'.'.join(keys)}' in {config_path()}"
                )
            return default
        node = node[k]
    return node


# ---- concrete getters -- one per value a script actually needs, rather than
# every caller spelling out the key path itself, so a renamed/restructured
# key only needs fixing here. ----

def get_db_path():
    # MATERIAL_TESTING_DB_PATH overrides config.yaml's database.path --
    # handy for a one-off run against a test/scratch database (e.g. while
    # developing the dashboard) without creating a whole separate
    # config.yaml just to change one value.
    override = os.environ.get("MATERIAL_TESTING_DB_PATH")
    if override:
        return override
    return _get("database", "path")


def get_tensile_dir():
    return _get("mark10_incoming", "tensile_dir")


def get_flexural_dir():
    return _get("mark10_incoming", "flexural_dir")


def get_curve_output_dir():
    return _get("curve_output", "base_dir")


def get_repo_dir():
    return _get("ingestion", "repo_dir")


def get_venv_dir():
    return _get("ingestion", "venv_dir")


def get_log_file():
    return _get("ingestion", "log_file")


def get_dashboard_port():
    return _get("dashboard", "port", default=8051, required=False)
