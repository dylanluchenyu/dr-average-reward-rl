"""Load exact historical source revisions without changing the working tree."""

from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = {
    "legacy": "dea267a309be2a8c184dc6f6c12c333694be86a2",
    "dual": "807e5c80f54c2eff1fe6b558edcf7b0d64347bd5",
}


@lru_cache(None)
def load_reference(name):
    """Return the original module, including its unchanged stopping rules."""
    revision = subprocess.check_output(
        ["git", "rev-parse", REVISIONS[name]], cwd=ROOT, text=True).strip()
    source = subprocess.check_output(
        ["git", "show", f"{revision}:robust_bellman.py"], cwd=ROOT, text=True)
    module_name = f"validation._{name}_{revision}"
    module = types.ModuleType(module_name)
    module.__file__ = f"git:{revision}:robust_bellman.py"
    module.revision = revision
    sys.modules[module_name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module
