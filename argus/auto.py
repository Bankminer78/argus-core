"""Zero-edit drop-in capture: `import argus.auto` re-execs under Argus when ARGUS_MODE is set.

Example:
    ARGUS_MODE=pm ARGUS_OUT=./cap python3 train.py
    ARGUS_MODE=pm ARGUS_OUT=./cap ARGUS_SKIP=2 ARGUS_PROF_GATED=1 python3 -c "import argus.auto; ..."
    ARGUS_MODE=pc+rm ARGUS_OUT=./cap python3 -m mypkg.bench
"""
from __future__ import annotations
import atexit
import json
import os
import sys
from pathlib import Path
from .capture import (
    _find_missing_ancestors,
    build_env,
    chown_to_caller,
    disassemble_sass_sources,
)

_TEARDOWN_REGISTERED = False


def _auto_teardown() -> None:
    out_raw = os.environ.get("ARGUS_OUT", "")
    if not out_raw:
        return
    out_dir = Path(out_raw).resolve()
    extra_dirs = [Path(p) for p in os.environ.get("ARGUS_CHOWN_DIRS", "").split(os.pathsep) if p]
    if not out_dir.is_dir():
        chown_to_caller(out_dir, extra_dirs=extra_dirs)
        return
    tag = os.environ.get("ARGUS_TAG", "cap")
    kernel = os.environ.get("ARGUS_KERNEL", "")
    if os.environ.get("ARGUS_DUMP_SASS", "1") != "0" and not (out_dir / "sass.txt").exists():
        try:
            disassemble_sass_sources([], out_dir, tag=tag, kernel=kernel, write_file=True)
        except Exception:
            pass
    meta_path = out_dir / "argus_meta.json"
    if not meta_path.exists():
        meta: dict[str, object] = {"mode": os.environ.get("ARGUS_MODE", ""), "tag": tag, "auto": True}
        if kernel:
            meta["kernel"] = kernel
        mstat_p = out_dir / f"{tag}_metrics.json"
        if mstat_p.exists():
            try:
                mstat = json.loads(mstat_p.read_text())
                for k in ("requested_metrics", "scheduled_metrics", "dropped_metrics"):
                    if k in mstat:
                        meta[k] = mstat[k]
            except (OSError, json.JSONDecodeError):
                pass
        try:
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        except OSError:
            pass
    chown_to_caller(out_dir, extra_dirs=extra_dirs)


if os.environ.get("ARGUS_MODE") and not os.environ.get("ARGUS_ACTIVE"):
    mode = os.environ["ARGUS_MODE"]
    out_dir = Path(os.environ.get("ARGUS_OUT", "/tmp/argus_out")).resolve()
    missing = _find_missing_ancestors(out_dir)
    existing_parent = missing[-1].parent if missing else out_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    chown_to_caller(out_dir, extra_dirs=missing, existing_parent=existing_parent)
    env = build_env(mode=mode, out=out_dir, base_env=dict(os.environ))
    env["ARGUS_ACTIVE"] = "1"
    if missing:
        env["ARGUS_CHOWN_DIRS"] = os.pathsep.join(str(p) for p in missing)
    argv = list(sys.orig_argv) if getattr(sys, "orig_argv", None) else [sys.executable] + sys.argv
    os.execvpe(argv[0], argv, env)
elif os.environ.get("ARGUS_ACTIVE") == "1" and not _TEARDOWN_REGISTERED:
    _TEARDOWN_REGISTERED = True
    atexit.register(_auto_teardown)
