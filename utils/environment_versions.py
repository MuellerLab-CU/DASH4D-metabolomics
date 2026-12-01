"""Capture Python import-package versions from the *running* Jupyter kernel.

Collect imports from the notebook and Python helpers and query package metadata
in the active interpreter. The script does not install packages. Missing and
unmapped distributions are reported without inferring versions.
"""

from __future__ import annotations

import ast
import csv
from collections import defaultdict
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys

# Some import/module names differ from their distribution names.
DISTRIBUTION_NAMES = {
    "PIL": "Pillow", "sklearn": "scikit-learn", "Bio": "biopython",
    "cv2": "opencv-python", "yaml": "PyYAML", "mpl_toolkits": "matplotlib",
    "adjustText": "adjustText", "dateutil": "python-dateutil",
}


def _import_roots(source: str) -> set[str]:
    """List nonrelative top-level imports without executing supplied source."""
    tree = ast.parse(source)
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node,
            ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def capture_python_environment(project_root: str | Path) -> tuple[str, str]:
    """Write package versions and path-safe runtime information.

    Version information comes from the active interpreter. All recorded source
    locations and returned report filenames are relative to the project root;
    no interpreter or home-directory path is exported.
    """
    root = Path(project_root).resolve()
    notebook = root / "visualization" / "metabolomics_paper_vis.ipynb"
    utils_dir = root / "utils"
    output = root / "environment" / "python"
    output.mkdir(parents=True, exist_ok=True)

    import_sources: dict[str, set[str]] = defaultdict(set)
    parse_issues: list[str] = []
    for path in sorted(utils_dir.glob("*.py")):
        try:
            roots = _import_roots(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            parse_issues.append(f"{path.relative_to(root)}: {exc}")
            continue
        for name in roots:
            import_sources[name].add(str(path.relative_to(root)))
    obj = json.loads(notebook.read_text(encoding="utf-8"))
    for idx, cell in enumerate(obj.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            roots = _import_roots(source)
        except SyntaxError as exc:
            parse_issues.append(
                f"{notebook.relative_to(root)} cell {idx}: {exc}")
            continue
        for name in roots:
            import_sources[
                name].add(f"{notebook.relative_to(root)} (cell {idx})")

    package_map = metadata.packages_distributions()
    stdlib = getattr(sys, "stdlib_module_names",
        set()) | set(sys.builtin_module_names)
    rows = []
    for name in sorted(import_sources, key=str.casefold):
        if name == "utils":
            rows.append((name, "(local DASH4D utility)", "", "local",
                "; ".join(sorted(import_sources[name]))))
            continue
        if name in stdlib or name == "__future__":
            rows.append((name, "(Python standard library)",
                platform.python_version(), "stdlib",
                "; ".join(sorted(import_sources[name]))))
            continue
        distribution_candidates = (
            [DISTRIBUTION_NAMES[name]] if name in DISTRIBUTION_NAMES else [
            ]) + list(package_map.get(name, []))
        if not distribution_candidates:
            distribution_candidates = [name]
        found = []
        for candidate in dict.fromkeys(distribution_candidates):
            try:
                found.append((candidate, metadata.version(candidate)))
            except metadata.PackageNotFoundError:
                continue
        if found:
            for distribution, version in found:
                rows.append((name, distribution, version, "installed",
                    "; ".join(sorted(import_sources[name]))))
        else:
            rows.append((name,
                "; ".join(dict.fromkeys(distribution_candidates)), "",
                "not found in active Python environment",
                "; ".join(sorted(import_sources[name]))))

    csv_path = output / "Python_imported_package_versions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["import_name", "distribution", "version", "status",
            "source_files"])
        writer.writerows(rows)

    kernel_name = (
        obj.get("metadata", {})
        .get("kernelspec", {})
        .get("name", "unknown")
    )
    info_path = output / "Python_environment.txt"
    info_path.write_text("\n".join([
        f"Python version: {sys.version}",
        f"Platform: {platform.platform()}",
        f"Notebook kernel: {kernel_name}",
        "Package versions were inspected from this running interpreter.",
        "Modules classified as stdlib/local are not separate distributions.",
        "Unresolved import sources: " + (
            "; ".join(parse_issues) if parse_issues else "none"),
        "",
    ]), encoding="utf-8")
    # Avoid echoing absolute project paths in notebook outputs.
    return str(csv_path.relative_to(root)), str(info_path.relative_to(root))


if __name__ == "__main__":
    # Can also be used independently of the notebook, in the intended kernel.
    # Example (from repository root): python -m utils.environment_versions
    capture_python_environment(Path(__file__).resolve().parents[1])
