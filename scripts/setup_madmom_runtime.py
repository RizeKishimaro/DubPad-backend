#!/usr/bin/env python3
"""Reuse a compatible madmom-infer runtime or create DubPad's isolated one."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from typing import Callable, Sequence


VERSION = "0.2.0"
CHECK = """
import madmom_infer
from madmom_infer.features.downbeats import RNNDownBeatProcessor, DBNDownBeatTrackingProcessor
assert madmom_infer.__version__ == '0.2.0', madmom_infer.__version__
assert RNNDownBeatProcessor and DBNDownBeatTrackingProcessor
print('MADMOM_INFER_FOUND')
"""
MARKER = ".dubpad-managed-runtime.json"
Runner = Callable[..., subprocess.CompletedProcess[str]]


def verify(python: Path, run: Runner = subprocess.run) -> tuple[bool, str]:
    if not python.is_file():
        return False, "interpreter does not exist"
    try:
        result = run(
            [str(python), "-c", CHECK], capture_output=True, text=True,
            timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    if result.returncode or "MADMOM_INFER_FOUND" not in result.stdout:
        return False, (result.stderr or result.stdout).strip() or "API check failed"
    return True, f"madmom-infer {VERSION} API is available"


def ensure_runtime(
    app_root: Path,
    *,
    configured_python: str | None = None,
    candidate_python: str | None = None,
    runtime_dir: Path | None = None,
    run: Runner = subprocess.run,
    create_venv: Callable[[Path], None] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[str, str]:
    app_root = app_root.expanduser().absolute()
    runtime_dir = runtime_dir or app_root / "data/runtime/madmom"
    if not runtime_dir.is_absolute():
        runtime_dir = app_root / runtime_dir

    candidates: list[Path] = []
    for value in (configured_python, candidate_python, str(runtime_dir / "bin/python")):
        if value:
            path = Path(value).expanduser()
            if not path.is_absolute() and path.parent != Path("."):
                path = app_root / path
            elif path.parent == Path("."):
                path = Path(which(value) or value)
            candidates.append(path)
    for name in ("python3", "python"):
        found = which(name)
        if found:
            candidates.append(Path(found))

    seen: set[str] = set()
    report: list[str] = []
    for candidate in candidates:
        key = os.path.normcase(os.path.abspath(candidate))
        if key in seen:
            continue
        seen.add(key)
        valid, reason = verify(candidate, run)
        if valid:
            report.append(f"Reusing madmom-infer runtime: {candidate}")
            return {"python": str(candidate), "action": "reused", "report": "\n".join(report)}
        report.append(f"Not compatible: {candidate} ({reason})")

    marker = runtime_dir / MARKER
    managed = False
    if marker.is_file():
        try:
            managed = json.loads(marker.read_text(encoding="utf-8")).get("managedBy") == "DubPad"
        except (OSError, json.JSONDecodeError):
            pass
    if runtime_dir.exists() and not managed:
        raise RuntimeError(
            f"The madmom runtime path {runtime_dir} exists but is not marked as DubPad-managed; "
            "it was left untouched. Set MADMOM_RUNTIME_DIR to another empty path."
        )

    python = runtime_dir / "bin/python"
    if not managed:
        report.append(f"Creating isolated madmom-infer environment: {runtime_dir}")
        if create_venv:
            create_venv(runtime_dir)
        else:
            venv.EnvBuilder(with_pip=True, clear=False, symlinks=(os.name != "nt")).create(runtime_dir)
        marker.write_text(
            json.dumps({"managedBy": "DubPad", "status": "installing"}, indent=2) + "\n",
            encoding="utf-8",
        )

    install = run(
        [str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-input", f"madmom-infer=={VERSION}"],
        cwd=str(app_root), capture_output=True, text=True, timeout=60 * 60, check=False,
    )
    if install.returncode:
        detail = (install.stderr or install.stdout).strip()
        raise RuntimeError(f"Could not install madmom-infer {VERSION}: {detail}")
    valid, reason = verify(python, run)
    if not valid:
        raise RuntimeError(f"madmom-infer installation verification failed: {reason}")
    marker.write_text(
        json.dumps({"managedBy": "DubPad", "package": f"madmom-infer=={VERSION}"}, indent=2) + "\n",
        encoding="utf-8",
    )
    report.append(f"Installed and verified madmom-infer {VERSION} in: {python}")
    return {"python": str(python), "action": "created", "report": "\n".join(report)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensure", action="store_true", required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--app-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--candidate-python")
    args = parser.parse_args(argv)
    try:
        result = ensure_runtime(
            args.app_root,
            configured_python=os.environ.get("MADMOM_PYTHON"),
            candidate_python=args.candidate_python,
            runtime_dir=Path(os.environ.get("MADMOM_RUNTIME_DIR", "data/runtime/madmom")),
        )
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1
    print(json.dumps(result) if args.json else result["report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
