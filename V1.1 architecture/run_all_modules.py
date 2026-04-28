from __future__ import annotations

import argparse
import ast
import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
THIS_FILE = Path(__file__).resolve()
LONG_RUNNING_SCRIPTS = {"collect_data.py", "main.py", "router.py"}
MANUAL_ONLY_SCRIPTS = {"train_model.py"}


@dataclass(frozen=True)
class ModuleInfo:
    path: Path
    executable: bool
    long_running: bool
    manual_only: bool

    @property
    def name(self) -> str:
        return self.path.name


def discover_modules() -> list[ModuleInfo]:
    modules = []
    for path in sorted(BASE_DIR.glob("*.py")):
        if path.resolve() == THIS_FILE:
            continue

        executable = has_main_guard(path)
        modules.append(
            ModuleInfo(
                path=path,
                executable=executable,
                long_running=path.name in LONG_RUNNING_SCRIPTS,
                manual_only=path.name in MANUAL_ONLY_SCRIPTS,
            )
        )

    return modules


def has_main_guard(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))

    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_main_guard(node.test):
            return True

    return False


def _is_main_guard(test: ast.AST) -> bool:
    if not isinstance(test, ast.Compare):
        return False

    if not isinstance(test.left, ast.Name) or test.left.id != "__name__":
        return False

    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False

    if len(test.comparators) != 1:
        return False

    comparator = test.comparators[0]
    return isinstance(comparator, ast.Constant) and comparator.value == "__main__"


def import_module(module_path: Path) -> None:
    module_name = f"_runner_{module_path.stem.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {module_path.name}")

    module = importlib.util.module_from_spec(spec)
    added_path = False
    base_dir_str = str(BASE_DIR)

    if base_dir_str not in sys.path:
        sys.path.insert(0, base_dir_str)
        added_path = True

    try:
        spec.loader.exec_module(module)
    finally:
        if added_path:
            sys.path.pop(0)


def run_import_checks(modules: list[ModuleInfo], stop_on_error: bool) -> list[str]:
    failures: list[str] = []

    for module in modules:
        try:
            import_module(module.path)
            print(f"[IMPORT OK] {module.name}")
        except Exception as exc:
            failures.append(module.name)
            print(f"[IMPORT FAIL] {module.name}: {exc}")
            if stop_on_error:
                break

    return failures


def run_script(module: ModuleInfo) -> int:
    print(f"[RUN] {module.name}")
    result = subprocess.run([sys.executable, str(module.path)], cwd=BASE_DIR)
    return result.returncode


def list_modules(modules: list[ModuleInfo]) -> None:
    print("Discovered modules:")
    for module in modules:
        kind = "script" if module.executable else "library"
        suffix = " (long-running)" if module.long_running else ""
        if module.manual_only:
            suffix += " (manual-only)"
        print(f" - {module.name}: {kind}{suffix}")


def parse_args(module_names: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Import every Python module under 'V1.0 architecture' and optionally "
            "execute script-style modules."
        )
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered modules and exit.",
    )
    parser.add_argument(
        "--skip-imports",
        action="store_true",
        help="Skip the import validation pass.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop as soon as one import or script execution fails.",
    )
    parser.add_argument(
        "--include-long-running",
        action="store_true",
        help="Allow long-running scripts such as main.py and router.py to execute.",
    )

    execution_group = parser.add_mutually_exclusive_group()
    execution_group.add_argument(
        "--run-script",
        choices=module_names,
        help="Execute one specific module as a script after the import checks.",
    )
    execution_group.add_argument(
        "--run-all-scripts",
        action="store_true",
        help="Execute every auto-runnable script after the import checks.",
    )

    return parser.parse_args()


def main() -> int:
    modules = discover_modules()
    args = parse_args([module.name for module in modules if module.executable])

    if args.list:
        list_modules(modules)
        return 0

    if not args.skip_imports:
        failures = run_import_checks(modules, stop_on_error=args.stop_on_error)
        if failures and args.stop_on_error:
            return 1
    else:
        failures = []

    if args.run_script:
        target = next(module for module in modules if module.name == args.run_script)
        if target.long_running and not args.include_long_running:
            print(
                f"[SKIP] {target.name} is long-running. "
                "Re-run with --include-long-running if you want to execute it."
            )
            return 0 if not failures else 1

        exit_code = run_script(target)
        if exit_code != 0:
            return exit_code

    elif args.run_all_scripts:
        scripts = [module for module in modules if module.executable]
        for module in scripts:
            if module.manual_only:
                print(
                    f"[SKIP] {module.name} is manual-only. "
                    "Run it explicitly with --run-script if needed."
                )
                continue

            if module.long_running and not args.include_long_running:
                print(
                    f"[SKIP] {module.name} is long-running. "
                    "Use --include-long-running to run it."
                )
                continue

            exit_code = run_script(module)
            if exit_code != 0:
                if args.stop_on_error:
                    return exit_code
                print(f"[RUN FAIL] {module.name} exited with code {exit_code}")

    if failures:
        print(f"[SUMMARY] Import failures: {', '.join(failures)}")
        return 1

    print("[SUMMARY] Module scan completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
