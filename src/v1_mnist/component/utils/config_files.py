"""Read YAML config files, and send every output path to its model's folder.

Results are grouped by model: ``outputs/<study>/<model>/<phase>/<step>/...``. A config may write an
output path without the model folder (``outputs/v1_mnist/p2_...``); ``read_yaml`` then adds it
(``outputs/v1_mnist/lenet5/p2_...``). The model's name is ``model.short_name`` in the ``base.yaml``
next to the config, never a value in the code. A path that already names a model folder is kept as
written, so a config can also read another model's results.

The configs of finished runs keep their original text this way: their SHA-256 is stored with the
results (and, for Phase 4, in the protocol stamps), so editing their paths would break that record.
Component code must read configs only through this module (``test_repository_rules.py`` checks it).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
BASE_NAME = "base.yaml"
# outputs/<study>/<phase>...: an output path with no model folder between the study and the phase.
NO_MODEL_FOLDER = re.compile(r"^(?P<study_root>(?:\./)?outputs/(?P<study>v\d+_\w+))/(?P<phase>p\d+_.+)$")


def _load(path: Path) -> dict[str, Any]:
    """The content of one YAML file; an empty file gives an empty dictionary."""
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def require_short_name(settings: dict[str, Any], source: str | Path) -> str:
    """Return ``model.short_name`` from ``settings``; stop if it is missing or not a folder name."""
    name = (settings.get("model") or {}).get("short_name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(
            f"{source}: model.short_name is {name!r}. Set it in {BASE_NAME} (for example lenet5): it "
            "names the model's folder under outputs/<study>/ (lower-case letters, digits and _)."
        )
    return name


def model_short_name(config_path: str | Path, study: str) -> str:
    """The model folder for a config: from the ``base.yaml`` next to it, else from the study's own."""
    base = Path(config_path).resolve().parent / BASE_NAME
    if not base.is_file():
        base = ROOT / "src" / study / "component" / "configs" / BASE_NAME
    if not base.is_file():
        raise FileNotFoundError(f"No {BASE_NAME} names the model for {config_path} (study {study})")
    return require_short_name(_load(base), base)


def add_model_folder(value: Any, config_path: str | Path) -> Any:
    """Add the model folder to every output path in ``value`` (dictionaries and lists included)."""
    if isinstance(value, dict):
        return {key: add_model_folder(item, config_path) for key, item in value.items()}
    if isinstance(value, list):
        return [add_model_folder(item, config_path) for item in value]
    if isinstance(value, str) and (match := NO_MODEL_FOLDER.match(value)):
        model = model_short_name(config_path, match["study"])
        return f"{match['study_root']}/{model}/{match['phase']}"
    return value


def read_yaml(path: str | Path) -> dict[str, Any]:
    """Read a config file, with the model folder added to its output paths."""
    return add_model_folder(_load(Path(path)), path)
