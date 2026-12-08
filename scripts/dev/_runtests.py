"""Tiny pytest-free runner: stubs `pytest.raises`, imports tests/test_anchor.py,
runs every test_* function, prints a green/red line per test.

Used because the dbnd env has no pytest and pip is blocked on this network.
"""
import sys
import types
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"expected {self.exc.__name__}, nothing raised")
        return issubclass(et, self.exc)


stub = types.ModuleType("pytest")
stub.raises = lambda e: _Raises(e)
sys.modules.setdefault("pytest", stub)

spec = ROOT / "tests" / "test_anchor.py"
mod = types.ModuleType("test_anchor")
mod.__file__ = str(spec)
exec(compile(spec.read_text(encoding="utf-8"), str(spec), "exec"), mod.__dict__)

tests = [(n, f) for n, f in vars(mod).items() if n.startswith("test_") and callable(f)]
passed, failed = 0, []
for name, fn in tests:
    try:
        fn()
        passed += 1
        print(f"PASS  {name}")
    except Exception:
        failed.append(name)
        print(f"FAIL  {name}")
        traceback.print_exc(limit=2)

print(f"\n{passed} passed, {len(failed)} failed, {len(tests)} total")
if failed:
    print("failed:", ", ".join(failed))
    sys.exit(1)
