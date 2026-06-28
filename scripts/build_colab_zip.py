"""Build DL-colab.zip with POSIX paths for Linux/Colab."""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "DL-colab.zip"

INCLUDE = [
    "colab",
    "configs",
    "models",
    "pipeline",
    "identity",
    "evaluation",
    "scripts",
    "report",
    "results",
    "deep_sort",
    "application_util",
    "tools",
    "run_extended.py",
    "evaluate_all.py",
    "evaluate_components.py",
    "requirements-extended.txt",
    "requirements-colab.txt",
    "requirements-report.txt",
    "README_EXTENDED.md",
    "SUBMISSION.md",
]

SKIP_PARTS = {"__pycache__", ".git", ".ipynb_checkpoints"}


def should_skip(path: Path) -> bool:
    return any(part in SKIP_PARTS for part in path.parts) or path.suffix == ".pyc"


def main() -> None:
    if OUT.exists():
        OUT.unlink()

    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in INCLUDE:
            src = ROOT / item
            if not src.exists():
                raise FileNotFoundError(src)

            if src.is_file():
                arcname = src.name.replace("\\", "/")
                zf.write(src, arcname)
                continue

            for path in sorted(src.rglob("*")):
                if path.is_dir() or should_skip(path.relative_to(ROOT)):
                    continue
                arcname = path.relative_to(ROOT).as_posix()
                zf.write(path, arcname)

    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
