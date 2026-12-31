"""Minimal CLI for Argus telemetry primitives."""
from __future__ import annotations
import argparse
import json
import signal
import subprocess
import sys
from pathlib import Path
from .capture import capture, list_metrics
from .run import open as open_run


def main(argv: list[str] | None = None) -> int:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    ap = argparse.ArgumentParser(prog="argus", description="Minimal raw GPU telemetry tools (Hopper + Blackwell)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build", help="Compile the 5 native shared libraries/binaries")

    p_c = sub.add_parser("capture", help="Run a command under pc|pm|range|rm|pc+rm telemetry")
    p_c.add_argument("--mode", choices=["pc", "pm", "range", "rm", "pc+rm"], default="pm")
    p_c.add_argument("--out", required=True, help="Output capture directory")
    p_c.add_argument("--tag", default="cap")
    p_c.add_argument("--metrics", default=None, help="Comma-separated CUPTI metric names or @preset (@l2-miss, @l2-hit, @pm-l2)")
    p_c.add_argument("--interval-ns", type=int, default=100, help="PM sampling interval in ns (32 ns floor on B200)")
    p_c.add_argument("--period", type=int, default=8, help="PC sampling log2(SM cycles), 5..31")
    p_c.add_argument("--kernel", default="", help="Optional kernel name substring filter")
    p_c.add_argument("--skip", type=int, default=0)
    p_c.add_argument("--max-ranges", type=int, default=256, help="Max launches to capture per process (0 = unlimited)")
    p_c.add_argument("--prof-gated", action="store_true")
    p_c.add_argument("--save-cdi", action="store_true", help="Also retain raw LOPDATA cdi_init/post files")
    p_c.add_argument("--allow-replay", action="store_true", help="Allow P>1 replay in range mode")
    p_c.add_argument("--strict-metrics", action="store_true", help="Fail-fast if any requested metric cannot fit in P=1")
    p_c.add_argument("--flush-l2", action="store_true", help="Scrub L2 cache (>=2x L2, min 256 MiB) at capture window entry for cold DRAM floor")
    p_c.add_argument("--flush-l2-each-range", action="store_true", help="Scrub L2 cache (>=2x L2, min 256 MiB) before every captured range for cold DRAM D* across multi-iteration captures")
    p_c.add_argument("--rm-cfg", default=None, help="Path to RM EXEC_REG_OPS program file")
    p_c.add_argument("--rm-regops", default=None, help='Inline RM writes: "0xOFF=0xVAL,..."')
    p_c.add_argument("--manifest", default=None, help="Optional JSON manifest (copied after capture)")
    p_c.add_argument("--op-marks", default=None, help="Optional ArgusOpMark binary/CSV dump (copied after capture)")
    p_c.add_argument("--pc-roles", default=None, help='Optional role JSON path or inline spec (e.g. "kmin@0-7:D,kmin@8-11:ML", "0-7:D,8-11:ML", or "0x0250-0x2140:D")')
    p_c.add_argument("--cubin", action="append", default=[], help="Extra .cubin/.fatbin/.so path for SASS dump (repeatable)")
    p_c.add_argument("--no-sass", action="store_true", help="Skip post-capture SASS disassembly (same as ARGUS_DUMP_SASS=0; Run.sass() still lazily disassembles saved *_mod*.cubin)")
    p_c.add_argument("--lock", default="/tmp/argus.lock", help="System-wide flock path (empty to disable)")
    p_c.add_argument("--retries", type=int, default=3, help="Auto-retry count on void 0-sample captures")
    p_c.add_argument("target", nargs=argparse.REMAINDER, help="Command after --")

    p_m = sub.add_parser("metrics", help="List available CUPTI metrics on the live GPU")
    p_m.add_argument("--mode", choices=["range", "pm"], default="range")
    p_m.add_argument("--pm", action="store_const", const="pm", dest="mode", help="Shorthand for --mode pm")
    p_m.add_argument("filter", nargs="?", default="")

    p_i = sub.add_parser("info", help="Print JSON summary of a capture directory")
    p_i.add_argument("dir")
    p_i.add_argument("--arch", default="auto")

    p_s = sub.add_parser("sql", help="Run SQL over a capture directory and print JSON rows")
    p_s.add_argument("dir")
    p_s.add_argument("query")
    p_s.add_argument("--arch", default="auto")
    p_s.add_argument("--pc-roles", default=None, help='Optional role JSON path or inline spec (e.g. "kmin@0-7:D,kmin@8-11:ML", "0-7:D,8-11:ML", or "0x0250-0x2140:D")')

    args = ap.parse_args(argv)
    if args.cmd == "build":
        script = Path(__file__).resolve().parent.parent / "native" / "build.sh"
        return subprocess.run(["bash", str(script)]).returncode

    if args.cmd == "capture":
        cmd = args.target[1:] if (args.target and args.target[0] == "--") else args.target
        if not cmd:
            ap.error("Provide target command after --")
        try:
            out = capture(
                cmd, args.out, mode=args.mode, tag=args.tag, metrics=args.metrics,
                interval_ns=args.interval_ns, period=args.period, kernel=args.kernel,
                skip=args.skip, max_ranges=args.max_ranges,
                prof_gated=(True if args.prof_gated else None),
                save_cdi=(True if args.save_cdi else None),
                allow_replay=(True if args.allow_replay else None),
                strict_metrics=(True if args.strict_metrics else None),
                flush_l2=(True if args.flush_l2 else None),
                flush_l2_each_range=(True if args.flush_l2_each_range else None),
                rm_cfg=args.rm_cfg, rm_regops=args.rm_regops, manifest=args.manifest,
                op_marks=args.op_marks, pc_roles=args.pc_roles, cubins=args.cubin or None,
                dump_sass=(False if args.no_sass else None),
                lock_path=args.lock or None, retries=args.retries,
            )
        except (RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps(open_run(out, tag=args.tag).meta(), indent=2, allow_nan=False))
        return 0

    if args.cmd == "metrics":
        try:
            for m in list_metrics(mode=args.mode, filt=args.filter):
                print(m)
        except BrokenPipeError:
            return 0
        except (RuntimeError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0

    if args.cmd == "info":
        print(json.dumps(open_run(args.dir, arch=args.arch).meta(), indent=2, allow_nan=False))
        return 0

    if args.cmd == "sql":
        r = open_run(args.dir, arch=args.arch)
        if args.pc_roles:
            r.set_pc_roles(args.pc_roles)
        print(json.dumps(r.sql(args.query), indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
