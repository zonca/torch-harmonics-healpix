"""Import the command-line scripts of scripts/ as modules and run their main()."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load_script(name: str) -> ModuleType:
    """Import scripts/<name>.py without executing its main()."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [name]):
        spec.loader.exec_module(mod)
    return mod


def run_main(mod: ModuleType, *args: object) -> None:
    """Call mod.main() with the given command-line arguments."""
    with mock.patch.object(sys, "argv", [mod.__name__, *map(str, args)]):
        mod.main()
