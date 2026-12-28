"""Capture runner: built-in flock locking, void-capture auto-retry, optional manifest & SASS dump."""
from __future__ import annotations
import fcntl
import json
import os
import shutil
import subprocess
from pathlib import Path


def native_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "native" / "build"


def find_cupti_lib() -> str:
    for base in [os.environ.get("CUDA_HOME", ""), "/usr/local/cuda",
                 *sorted((str(p) for p in Path("/usr/local").glob("cuda-*")), reverse=True)]:
        if base:
            p = Path(base) / "extras" / "CUPTI" / "lib64"
            if p.is_dir():
                return str(p)
    return ""


def build_env(mode: str, out: str | Path, *, tag: str = "cap",
              metrics: str | None = None, interval_ns: int = 100,
              period: int = 8, kernel: str = "", skip: int = 0,
              max_ranges: int = 32, prof_gated: bool = False,
              save_cdi: bool = False, allow_replay: bool = False,
              rm_cfg: str | None = None, rm_regops: str | None = None,
              reg_ovr: str | None = None, reg_add: str | None = None,
              base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct environment variables for any Argus native primitive mode:
    'pc', 'pm', 'range', 'rm', or 'pc+rm' (simultaneous PC sampling + SMPC-only %pm0..%pm7!).
    """
    nb = native_dir()
    env = dict(base_env if base_env is not None else os.environ)
    cupti_lib = find_cupti_lib()
    if cupti_lib:
        ld = env.get("LD_LIBRARY_PATH", "")
        if cupti_lib not in ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"{cupti_lib}:{ld}" if ld else cupti_lib

    env["ARGUS_OUT"] = str(Path(out).resolve())
    env["ARGUS_TAG"] = tag
    env["ARGUS_PERIOD"] = str(period)
    env["ARGUS_INTERVAL_NS"] = str(interval_ns)
    env["ARGUS_SKIP"] = str(skip)
    env["ARGUS_MAX_RANGES"] = str(max_ranges)
    env["ARGUS_PROF_GATED"] = "1" if prof_gated else "0"
    env["ARGUS_SAVE_CDI"] = "1" if save_cdi else "0"
    env["ARGUS_ALLOW_REPLAY"] = "1" if allow_replay else "0"
    if kernel:
        env["ARGUS_KERNEL"] = kernel
    if metrics:
        env["ARGUS_METRICS"] = metrics
    if rm_cfg:
        env["ARGUS_RM_CFG"] = rm_cfg
    if rm_regops:
        env["ARGUS_RM_REGOPS"] = rm_regops
    if reg_ovr:
        env["ARGUS_REGOVR"] = reg_ovr
    if reg_add:
        env["ARGUS_REGADD"] = reg_add

    preloads: list[str] = []
    if env.get("LD_PRELOAD"):
        preloads.append(env["LD_PRELOAD"])

    if mode == "pc":
        env["CUDA_INJECTION64_PATH"] = str(nb / "libargus_pc.so")
        preloads.append(str(nb / "libargus_tap.so"))
    elif mode == "pm":
        env["ARGUS_MODE"] = "pm"
        env["CUDA_INJECTION64_PATH"] = str(nb / "libargus_pm.so")
    elif mode == "range":
        env["ARGUS_MODE"] = "range"
        env["CUDA_INJECTION64_PATH"] = str(nb / "libargus_pm.so")
    elif mode == "rm":
        preloads.append(str(nb / "libargus_rm.so"))
    elif mode == "pc+rm":
        # Live-verified on B200: PC Sampling + SMPC-only 0x424800 %pm0..%pm7 simultaneously!
        env["CUDA_INJECTION64_PATH"] = str(nb / "libargus_pc.so")
        env["ARGUS_SMPC_ONLY"] = "1"
        preloads.append(str(nb / "libargus_tap.so"))
        preloads.append(str(nb / "libargus_rm.so"))
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected pc|pm|range|rm|pc+rm")

    if preloads:
        env["LD_PRELOAD"] = ":".join(preloads)
    return env


def _dump_sass_if_binary(cmd: list[str], out_dir: Path) -> None:
    cuobj = shutil.which("cuobjdump")
    if not cuobj:
        for p in sorted(Path("/usr/local").glob("cuda*/bin/cuobjdump"), reverse=True):
            cuobj = str(p); break
    if not cuobj:
        return
    for tok in cmd:
        p = Path(tok)
        if p.is_file() and os.access(p, os.X_OK):
            r = subprocess.run([cuobj, "--dump-sass", str(p)], capture_output=True, text=True)
            if r.returncode == 0 and "code for sm_" in r.stdout:
                (out_dir / "sass.txt").write_text(r.stdout)
                return


def _is_void_capture(out_dir: Path, tag: str, mode: str) -> bool:
    if mode not in ("pm", "range", "pc", "pc+rm"):
        return False
    lf = out_dir / f"{tag}_launches.jsonl"
    if not lf.exists() or lf.stat().st_size == 0:
        return True
    rows = [json.loads(line) for line in lf.read_text().splitlines() if line.strip()]
    return not any(r.get("samples", 0) > 0 for r in rows)


def capture(cmd: list[str], out: str | Path, *, mode: str = "pm", tag: str = "cap",
            lock_path: str | None = "/tmp/argus.lock", retries: int = 3,
            manifest: str | Path | None = None, dump_sass: bool = True, **kwargs) -> Path:
    """Run `cmd` under Argus telemetry with built-in flock serialization and void-capture auto-retry."""
    out_dir = Path(out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if manifest:
        shutil.copy2(manifest, out_dir / "manifest.json")
    if dump_sass:
        _dump_sass_if_binary(cmd, out_dir)

    env = build_env(mode=mode, out=out_dir, tag=tag, **kwargs)
    lock_file = os.environ.get("ARGUS_LOCK", lock_path or "")

    def _run_once() -> int:
        # Clear stale launches file before each attempt
        lf = out_dir / f"{tag}_launches.jsonl"
        if lf.exists():
            lf.unlink()
        return subprocess.run(cmd, env=env).returncode

    def _open_lock(path_str: str):
        try:
            return open(path_str, "a+")
        except PermissionError:
            return open("/dev/shm/argus.lock", "a+")

    last_rc = 0
    attempts = max(1, retries) if mode in ("pm", "pc", "pc+rm") else 1
    for attempt in range(attempts):
        if lock_file:
            with _open_lock(lock_file) as lk:
                fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
                try:
                    last_rc = _run_once()
                finally:
                    fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
        else:
            last_rc = _run_once()
        if last_rc == 0 and not _is_void_capture(out_dir, tag, mode):
            break

    meta = {"mode": mode, "tag": tag, "cmd": cmd, "returncode": last_rc}
    (out_dir / "argus_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


def _is_priv_error(rc: int, stderr: str) -> bool:
    if rc == 120 or "INSUFFICIENT_PRIVILEGES" in stderr:
        return True
    try:
        params = Path("/proc/driver/nvidia/params").read_text()
        if "RmProfilingAdminOnly: 1" in params and os.geteuid() != 0:
            return True
    except OSError:
        pass
    return False


def list_metrics(mode: str = "range", filt: str = "", *, _exe: Path | None = None) -> list[str]:
    """List all supported CUPTI base metrics on the live GPU."""
    exe = _exe if _exe is not None else (native_dir() / "argus_metrics")
    if not exe.exists():
        raise RuntimeError(f"{exe} not found — run `python3 -m argus build` first")
    env = dict(os.environ)
    cl = find_cupti_lib()
    if cl:
        env["LD_LIBRARY_PATH"] = f"{cl}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    args = [str(exe), "--pm" if mode == "pm" else "--range"]
    if filt:
        args.append(filt)
    r = subprocess.run(args, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        parts = [f"argus_metrics failed (exit {r.returncode})"]
        err = (r.stderr or "").strip()
        if err:
            parts.append(err)
        if _is_priv_error(r.returncode, err):
            parts.append("Hint: run with sudo or set NVreg_RestrictProfilingToAdminUsers=0")
        raise RuntimeError("\n".join(parts))
    return [line for line in r.stdout.splitlines() if line]
