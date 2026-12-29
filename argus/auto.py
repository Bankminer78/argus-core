"""Zero-edit drop-in capture: `import argus.auto` re-execs under Argus when ARGUS_MODE is set.

Example:
    ARGUS_MODE=pm ARGUS_OUT=./cap python3 train.py
    ARGUS_MODE=pm ARGUS_OUT=./cap ARGUS_SKIP=2 ARGUS_PROF_GATED=1 python3 -c "import argus.auto; ..."
    ARGUS_MODE=pc+rm ARGUS_OUT=./cap python3 -m mypkg.bench
"""
from __future__ import annotations
import os
import sys
from .capture import build_env

if os.environ.get("ARGUS_MODE") and not os.environ.get("ARGUS_ACTIVE"):
    mode = os.environ["ARGUS_MODE"]
    out = os.environ.get("ARGUS_OUT", "/tmp/argus_out")
    env = build_env(mode=mode, out=out, base_env=dict(os.environ))
    env["ARGUS_ACTIVE"] = "1"
    argv = list(sys.orig_argv) if getattr(sys, "orig_argv", None) else [sys.executable] + sys.argv
    os.execvpe(argv[0], argv, env)
