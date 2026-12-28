"""Zero-edit drop-in capture: `import argus.auto` re-execs under Argus when ARGUS_MODE is set.

Example:
    ARGUS_MODE=pm ARGUS_OUT=./cap python train.py
    ARGUS_MODE=pc ARGUS_OUT=./cap python train.py
    ARGUS_MODE=pc+rm ARGUS_OUT=./cap python train.py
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
    os.execvpe(sys.executable, [sys.executable] + sys.argv, env)
