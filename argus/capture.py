"""Capture runner: built-in flock locking, void-capture auto-retry, L2 flush, optional manifest & SASS dump."""
from __future__ import annotations
import ctypes
import fcntl
import json
import os
import shutil
import subprocess
from pathlib import Path


METRIC_PRESETS: dict[str, tuple[str, ...]] = {
    # Verified strict P=1 on Blackwell B200 (GB100, 184 LTS slices): 3-floor base + full eviction-priority
    # L2 read-miss attribution (PERSISTING=evict_last vs NORMAL vs NORMAL_DEMOTE vs EVICT_FIRST) + per-slice DRAM fills.
    "l2-miss": (
        "sm__cycles_elapsed.sum",
        "sm__cycles_active.sum",
        "sm__pipe_tensor_cycles_active.sum",
        "l1tex__m_xbar2l1tex_read_bytes.sum",
        "lts__t_sectors_srcunit_tex_op_read_evict_last_lookup_miss.sum",
        "lts__t_sectors_srcunit_tex_op_read_evict_normal_lookup_miss.sum",
        "lts__t_sectors_srcunit_tex_op_read_evict_normal_demote_lookup_miss.sum",
        "lts__t_sectors_srcunit_tex_op_read_evict_first_lookup_miss.sum",
        "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
        "lts__t_sectors_srcunit_tex_lookup_miss.sum",
        "lts__t_sectors_lookup_miss.sum",
        "lts__d_sectors_fill_device.sum",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
    ),
    # Verified strict P=1 on Blackwell B200 (GB100): 3-floor base + full eviction-priority L2 read-hit attribution.
    "l2-hit": (
        "sm__cycles_elapsed.sum",
        "sm__cycles_active.sum",
        "sm__pipe_tensor_cycles_active.sum",
        "l1tex__m_xbar2l1tex_read_bytes.sum",
        "lts__t_sectors_srcunit_tex_op_read_evict_last_lookup_hit.sum",
        "lts__t_sectors_srcunit_tex_op_read_evict_normal_lookup_hit.sum",
        "lts__t_sectors_srcunit_tex_op_read_evict_normal_demote_lookup_hit.sum",
        "lts__t_sectors_srcunit_tex_op_read_evict_first_lookup_hit.sum",
        "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
        "lts__t_sectors_lookup_hit.sum",
        "lts__d_sectors_fill_device.sum",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
    ),
    # Verified strict P=1 in PM sampling mode (down to 32 ns on B200): real-time SM/TC/DRAM + TEX L2 hit-rate waveform.
    "pm-l2": (
        "sm__cycles_active.sum",
        "sm__pipe_tensor_cycles_active_realtime.sum",
        "lts__t_sectors_srcunit_tex.sum",
        "lts__average_t_sector_hit_rate_srcunit_tex_realtime.pct",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
    ),
}


def resolve_metrics(spec: str | None) -> str | None:
    """Expand `@preset` (or bare preset names from `METRIC_PRESETS`) inside a comma-separated metric spec."""
    if spec is None:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for raw_tok in spec.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok.startswith("@"):
            name = tok[1:]
            if name not in METRIC_PRESETS:
                avail = ", ".join(f"@{k}" for k in sorted(METRIC_PRESETS))
                raise ValueError(f"Unknown metric preset {tok!r}; available presets: {avail}")
            expanded = METRIC_PRESETS[name]
        elif tok in METRIC_PRESETS:
            expanded = METRIC_PRESETS[tok]
        else:
            expanded = (tok,)
        for m in expanded:
            if m not in seen:
                seen.add(m)
                out.append(m)
    return ",".join(out) if out else None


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


def build_env(mode: str, out: str | Path, *, tag: str | None = None,
              metrics: str | None = None, interval_ns: int | None = None,
              period: int | None = None, kernel: str | None = None, skip: int | None = None,
              max_ranges: int | None = None, prof_gated: bool | None = None,
              save_cdi: bool | None = None, allow_replay: bool | None = None,
              strict_metrics: bool | None = None, flush_l2: bool | int | str | None = None,
              flush_l2_each_range: bool | None = None,
              rm_cfg: str | None = None, rm_regops: str | None = None,
              reg_ovr: str | None = None, reg_add: str | None = None,
              base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct environment variables for any Argus native primitive mode:
    'pc', 'pm', 'range', 'rm', or 'pc+rm' (simultaneous PC sampling + SMPC-only %pm0..%pm7!).

    Any parameter left as None preserves an existing ARGUS_* variable from `base_env`/`os.environ`
    (falling back to the documented default only when unset).
    """
    nb = native_dir()
    env = dict(base_env if base_env is not None else os.environ)
    cupti_lib = find_cupti_lib()
    if cupti_lib:
        ld = env.get("LD_LIBRARY_PATH", "")
        if cupti_lib not in ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"{cupti_lib}:{ld}" if ld else cupti_lib

    def _set_or_default(key: str, val: object, default: str) -> None:
        if val is not None:
            env[key] = str(val)
        else:
            env.setdefault(key, default)

    env["ARGUS_OUT"] = str(Path(out).resolve())
    _set_or_default("ARGUS_TAG", tag, "cap")
    _set_or_default("ARGUS_PERIOD", period, "8")
    _set_or_default("ARGUS_INTERVAL_NS", interval_ns, "100")
    _set_or_default("ARGUS_SKIP", skip, "0")
    _set_or_default("ARGUS_MAX_RANGES", max_ranges, "256")
    _set_or_default("ARGUS_PROF_GATED", ("1" if prof_gated else "0") if prof_gated is not None else None, "0")
    _set_or_default("ARGUS_SAVE_CDI", ("1" if save_cdi else "0") if save_cdi is not None else None, "0")
    _set_or_default("ARGUS_ALLOW_REPLAY", ("1" if allow_replay else "0") if allow_replay is not None else None, "0")
    _set_or_default("ARGUS_STRICT_METRICS", ("1" if strict_metrics else "0") if strict_metrics is not None else None, "0")
    if flush_l2_each_range:
        env["ARGUS_FLUSH_L2"] = "each"
    elif flush_l2 is not None:
        if isinstance(flush_l2, bool):
            env["ARGUS_FLUSH_L2"] = "1" if flush_l2 else "0"
        else:
            env["ARGUS_FLUSH_L2"] = str(flush_l2)
    else:
        env.setdefault("ARGUS_FLUSH_L2", "0")
    if kernel:
        env["ARGUS_KERNEL"] = kernel
    if metrics:
        env["ARGUS_METRICS"] = resolve_metrics(metrics) or metrics
    elif env.get("ARGUS_METRICS"):
        env["ARGUS_METRICS"] = resolve_metrics(env["ARGUS_METRICS"]) or env["ARGUS_METRICS"]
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


def _filter_sass_by_kernel(sass_text: str, kernel: str, captured_kernels: set[str] | None = None) -> str:
    """Keep only `Function : <name>` blocks matching `--kernel` (or recorded launch names)."""
    if not kernel:
        return sass_text
    kept: list[str] = []
    header_lines: list[str] = []
    cur_fn: str | None = None
    cur_block: list[str] = []
    cap = captured_kernels or set()

    def _flush() -> None:
        if cur_fn is not None and (kernel in cur_fn or cur_fn in cap):
            if not kept and header_lines:
                kept.extend(header_lines)
            kept.extend(cur_block)

    for line in sass_text.splitlines():
        s = line.strip()
        if s.startswith("Function :"):
            _flush()
            cur_fn = s.split(":", 1)[1].strip()
            cur_block = [line]
        elif cur_fn is None:
            if s.startswith("code for sm_") or s.startswith("Fatbin"):
                header_lines.append(line)
        else:
            cur_block.append(line)
    _flush()
    return "\n".join(kept) + ("\n" if kept else "")


def _find_missing_ancestors(target: Path) -> list[Path]:
    """Return paths from `target` upward that do not exist yet (for chowning newly created dirs)."""
    missing: list[Path] = []
    cur = target
    while not cur.exists() and cur != cur.parent:
        missing.append(cur)
        cur = cur.parent
    return missing


def _resolve_caller_uid_gid(out_dir: Path, existing_parent: Path | None = None) -> tuple[int, int] | None:
    """Resolve non-root caller (uid, gid) when running under sudo or inside a user-owned parent dir."""
    if os.geteuid() != 0:
        return None
    su, sg = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if su is not None and sg is not None:
        try:
            uid, gid = int(su), int(sg)
            if uid > 0 or gid > 0:
                return (uid, gid)
        except ValueError:
            pass
    cand = existing_parent
    if cand is None:
        cur = out_dir.parent
        while not cur.exists() and cur != cur.parent:
            cur = cur.parent
        cand = cur
    try:
        st = cand.stat()
        if st.st_uid != 0:
            return (st.st_uid, st.st_gid)
    except OSError:
        pass
    return None


def chown_to_caller(out_dir: Path, *, extra_dirs: list[Path] | None = None,
                    extra_files: list[Path] | None = None,
                    existing_parent: Path | None = None) -> None:
    """Hand ownership of `out_dir`, all files inside it (including dotfiles), newly created
    ancestor directories, and root-owned external artifacts (e.g. `--manifest` / `--op-marks`)
    back to the invoking non-root user when running under sudo."""
    ug = _resolve_caller_uid_gid(out_dir, existing_parent=existing_parent)
    if ug is None:
        return
    uid, gid = ug

    def _safe_lchown(p: Path) -> None:
        try:
            os.lchown(p, uid, gid)
        except OSError:
            pass

    for d in (extra_dirs or []):
        if d.exists():
            _safe_lchown(d)
    for f in (extra_files or []):
        try:
            if f.exists() and f.lstat().st_uid == 0:
                _safe_lchown(f)
        except OSError:
            pass
    if not out_dir.exists():
        return
    _safe_lchown(out_dir)
    for root, dirs, files in os.walk(out_dir):
        rp = Path(root)
        for name in dirs:
            _safe_lchown(rp / name)
        for name in files:
            _safe_lchown(rp / name)


def flush_l2(size_mb: int | None = None, device: int = 0) -> int:
    """Scrub the active CUDA device's L2 cache via libcuda Driver API (`>=2x L2`, min 256 MiB).

    Resets persisting L2 lines (`cuCtxResetPersistingL2Cache`), allocates a scratch buffer,
    executes a synchronous `cuMemsetD32`, and frees it. Works in PyTorch, CuPy, or bare Python
    scripts (e.g. right before `cudaProfilerStart()`) with zero external dependencies.
    Returns the exact number of bytes scrubbed.
    """
    lib = None
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        raise RuntimeError("argus.flush_l2(): libcuda.so.1 not found")

    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_uint = ctypes.c_uint
    c_size_t = ctypes.c_size_t
    c_uint64 = ctypes.c_uint64

    ctx = c_void_p(0)
    rc = lib.cuCtxGetCurrent(ctypes.byref(ctx))
    pushed = False
    dev = c_int(device)
    if rc != 0 or not ctx.value:
        rc = lib.cuInit(c_uint(0))
        if rc != 0:
            raise RuntimeError(f"argus.flush_l2(): cuInit failed ({rc})")
        rc = lib.cuDeviceGet(ctypes.byref(dev), c_int(device))
        if rc != 0:
            raise RuntimeError(f"argus.flush_l2(): cuDeviceGet({device}) failed ({rc})")
        rc = lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)
        if rc != 0:
            raise RuntimeError(f"argus.flush_l2(): cuDevicePrimaryCtxRetain failed ({rc})")
        rc = lib.cuCtxPushCurrent_v2(ctx)
        if rc != 0:
            lib.cuDevicePrimaryCtxRelease_v2(dev)
            raise RuntimeError(f"argus.flush_l2(): cuCtxPushCurrent_v2 failed ({rc})")
        pushed = True
    else:
        lib.cuCtxGetDevice(ctypes.byref(dev))

    try:
        l2_sz = c_int(0)
        # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
        lib.cuDeviceGetAttribute(ctypes.byref(l2_sz), c_int(38), dev)
        if size_mb is not None:
            nbytes = int(size_mb) << 20
        else:
            nbytes = max(256 << 20, max(0, int(l2_sz.value)) * 2)
        nbytes &= ~3
        if nbytes < 4:
            raise ValueError(f"Invalid flush_l2 size: {size_mb!r}")

        reset_fn = getattr(lib, "cuCtxResetPersistingL2Cache", None)
        if reset_fn is not None:
            reset_fn()

        ptr = c_uint64(0)
        alloc_fn = getattr(lib, "cuMemAlloc_v2", lib.cuMemAlloc)
        memset_fn = getattr(lib, "cuMemsetD32_v2", lib.cuMemsetD32)
        free_fn = getattr(lib, "cuMemFree_v2", lib.cuMemFree)
        alloc_fn.argtypes = [ctypes.POINTER(c_uint64), c_size_t]
        memset_fn.argtypes = [c_uint64, c_uint, c_size_t]
        free_fn.argtypes = [c_uint64]

        rc = alloc_fn(ctypes.byref(ptr), c_size_t(nbytes))
        if rc != 0 or not ptr.value:
            raise RuntimeError(f"argus.flush_l2(): cuMemAlloc({nbytes} B) failed ({rc})")
        try:
            rc = memset_fn(ptr, c_uint(0x5A5A5A5A), c_size_t(nbytes // 4))
            if rc != 0:
                raise RuntimeError(f"argus.flush_l2(): cuMemsetD32 failed ({rc})")
            rc = lib.cuCtxSynchronize()
            if rc != 0:
                raise RuntimeError(f"argus.flush_l2(): cuCtxSynchronize failed ({rc})")
        finally:
            free_fn(ptr)
        return nbytes
    finally:
        if pushed:
            popped = c_void_p(0)
            lib.cuCtxPopCurrent_v2(ctypes.byref(popped))
            lib.cuDevicePrimaryCtxRelease_v2(dev)


def disassemble_sass_sources(cmd: list[str], out_dir: Path, tag: str = "cap",
                             cubins: list[str | Path] | None = None,
                             kernel: str = "", write_file: bool = True) -> str:
    """Disassemble runtime-loaded cubins, explicit --cubin files, and executable/.cubin/.fatbin/.so cmd tokens.

    When `kernel` (`--kernel`) is set, skips unrelated ELF cubins and filters `sass.txt` to matching functions
    so PyTorch processes don't dump 300k+ unrelated library SASS rows. Returns the disassembled SASS text
    and writes `out_dir / "sass.txt"` when `write_file=True` and `out_dir` is writable.
    """
    cuobj = shutil.which("cuobjdump")
    if not cuobj:
        for p in sorted(Path("/usr/local").glob("cuda*/bin/cuobjdump"), reverse=True):
            cuobj = str(p); break
    if not cuobj:
        return ""

    captured_kernels: set[str] = set()
    lf = out_dir / f"{tag}_launches.jsonl"
    if lf.exists():
        for line in lf.read_text().splitlines():
            if line.strip():
                try:
                    kn = json.loads(line).get("kernel", "")
                    if kn:
                        captured_kernels.add(kn)
                except json.JSONDecodeError:
                    pass

    candidates: list[Path] = []
    # 1. Runtime-captured cubins from CUPTI MODULE_LOADED (covers cuModuleLoad, cuModuleLoadData, Triton, JIT)
    mod_cubins = sorted(out_dir.glob(f"{tag}_mod*.cubin"))
    if not mod_cubins:
        mod_cubins = sorted(out_dir.glob("*_mod*.cubin"))
    candidates.extend(mod_cubins)
    # 2. Explicit --cubin paths
    for c in (cubins or []):
        p = Path(c)
        if p.is_file():
            candidates.append(p)
    # 3. All cmd tokens that are executables or .cubin / .fatbin / .so files
    for tok in cmd:
        p = Path(tok)
        if p.is_file() and (os.access(p, os.X_OK) or p.suffix in (".cubin", ".fatbin", ".so")):
            candidates.append(p)

    import hashlib
    needles = [kernel.encode()] + [k.encode() for k in captured_kernels] if kernel else []
    seen: set[Path] = set()
    seen_sha: set[str] = set()
    chunks: list[str] = []
    for p in candidates:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        try:
            data = rp.read_bytes()
        except OSError:
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen_sha:
            continue
        seen_sha.add(digest)
        # Fast pre-filter for uncompressed ELF .cubin files when --kernel is active
        if needles and rp.suffix == ".cubin" and data[:4] == b"\x7fELF":
            if not any(n in data for n in needles):
                continue
        r = subprocess.run([cuobj, "--dump-sass", str(rp)], capture_output=True, text=True)
        if r.returncode == 0 and "code for sm_" in r.stdout:
            out_txt = _filter_sass_by_kernel(r.stdout, kernel, captured_kernels) if kernel else r.stdout
            if out_txt.strip():
                chunks.append(out_txt)
    text = "\n".join(chunks)
    if text and write_file:
        sass_path = out_dir / "sass.txt"
        try:
            sass_path.write_text(text)
            if os.geteuid() == 0:
                try:
                    st = out_dir.stat()
                    if st.st_uid != 0:
                        os.lchown(sass_path, st.st_uid, st.st_gid)
                except OSError:
                    pass
        except OSError:
            pass
    return text


def _dump_sass_sources(cmd: list[str], out_dir: Path, tag: str = "cap",
                       cubins: list[str | Path] | None = None,
                       kernel: str = "") -> None:
    if os.environ.get("ARGUS_DUMP_SASS", "1") == "0":
        return
    disassemble_sass_sources(cmd, out_dir, tag=tag, cubins=cubins, kernel=kernel, write_file=True)


def _is_void_capture(out_dir: Path, tag: str, mode: str) -> bool:
    if mode not in ("pm", "range", "pc", "pc+rm"):
        return False
    lf = out_dir / f"{tag}_launches.jsonl"
    if not lf.exists() or lf.stat().st_size == 0:
        return True
    rows = [json.loads(line) for line in lf.read_text().splitlines() if line.strip()]
    return not any(r.get("samples", 0) > 0 for r in rows)


def open_lock_fd(path_str: str) -> int:
    """Open a shared lock file usable by both root and non-root callers on sticky /tmp.

    Opening an existing file with O_RDONLY (no O_CREAT) avoids Linux fs.protected_regular=2
    EACCES when root opens a user-owned file in /tmp, and works even on a 0644 root-owned file.
    flock(2) enforces mutual exclusion identically on O_RDONLY and O_RDWR descriptors.
    Never silently falls back to a different lock path (which would break mutual exclusion).
    """
    try:
        return os.open(path_str, os.O_RDONLY)
    except FileNotFoundError:
        pass
    try:
        fd = os.open(path_str, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o666)
        try:
            os.fchmod(fd, 0o666)
        except OSError:
            pass
        return fd
    except FileExistsError:
        return os.open(path_str, os.O_RDONLY)
    except OSError as exc:
        raise RuntimeError(f"Cannot open lock file {path_str!r}: {exc} (pass --lock '' to disable)") from exc


def capture(cmd: list[str], out: str | Path, *, mode: str = "pm", tag: str = "cap",
            lock_path: str | None = "/tmp/argus.lock", retries: int = 3,
            manifest: str | Path | None = None, op_marks: str | Path | None = None,
            pc_roles: str | Path | None = None,
            cubins: list[str | Path] | None = None,
            dump_sass: bool | None = None, **kwargs) -> Path:
    """Run `cmd` under Argus telemetry with built-in flock serialization and void-capture auto-retry."""
    out_dir = Path(out).resolve()
    missing_ancestors = _find_missing_ancestors(out_dir)
    existing_parent = missing_ancestors[-1].parent if missing_ancestors else out_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    env = build_env(mode=mode, out=out_dir, tag=tag, **kwargs)
    lock_file = os.environ.get("ARGUS_LOCK", lock_path or "")

    def _run_once() -> int:
        # Clear stale capture outputs & multi-process sequence counter before each attempt
        for pat in (
            f"{tag}_launches.jsonl", f".{tag}_seq", f"{tag}_metrics.json", f"{tag}_pma.bin", f"{tag}_ioctl.log",
            f"{tag}_range_r*.csv", f"{tag}_pm_r*.csv", f"{tag}_units_r*.bin", f"{tag}_pc_r*.csv",
        ):
            for fp in out_dir.glob(pat):
                try:
                    fp.unlink()
                except OSError:
                    pass
        return subprocess.run(cmd, env=env).returncode

    last_rc = 0
    attempts = max(1, retries) if mode in ("pm", "pc", "pc+rm") else 1
    for attempt in range(attempts):
        if lock_file:
            lk_fd = open_lock_fd(lock_file)
            try:
                fcntl.flock(lk_fd, fcntl.LOCK_EX)
                try:
                    last_rc = _run_once()
                finally:
                    fcntl.flock(lk_fd, fcntl.LOCK_UN)
            finally:
                os.close(lk_fd)
        else:
            last_rc = _run_once()
        if last_rc == 121:
            break  # strict-metrics abort: do not retry
        if last_rc == 0 and not _is_void_capture(out_dir, tag, mode):
            break

    # Copy manifest & optional device-side op_marks AFTER capture so runtime-emitted files are preserved.
    extra_chown_files: list[Path] = []
    if manifest:
        mp = Path(manifest).resolve()
        dst = (out_dir / "manifest.json").resolve()
        if mp.exists():
            extra_chown_files.append(mp)
            if mp != dst:
                shutil.copy2(mp, dst)
        else:
            import sys
            print(f"[argus] warning: --manifest {manifest!r} not found after capture", file=sys.stderr)

    if op_marks:
        omp = Path(op_marks).resolve()
        om_dst = (out_dir / ("op_marks.csv" if omp.suffix == ".csv" else "op_marks.bin")).resolve()
        if omp.exists():
            extra_chown_files.append(omp)
            if omp != om_dst:
                shutil.copy2(omp, om_dst)
        else:
            import sys
            print(f"[argus] warning: --op-marks {op_marks!r} not found after capture", file=sys.stderr)

    if pc_roles:
        prp = Path(pc_roles).resolve()
        pr_dst = (out_dir / "pc_roles.json").resolve()
        if prp.is_file():
            extra_chown_files.append(prp)
            if prp != pr_dst:
                shutil.copy2(prp, pr_dst)
        else:
            from .run import Run as _Run
            try:
                norm_roles = _Run._normalize_roles(str(pc_roles))
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                import sys
                print(f"[argus] warning: --pc-roles {pc_roles!r} not found after capture", file=sys.stderr)
            else:
                pr_dst.write_text(json.dumps(norm_roles, indent=2) + "\n")

    kernel_filter = str(kwargs.get("kernel", "") or "")
    should_dump_sass = (env.get("ARGUS_DUMP_SASS", "1") != "0") if dump_sass is None else bool(dump_sass)
    if should_dump_sass:
        if dump_sass is True:
            disassemble_sass_sources(cmd, out_dir, tag=tag, cubins=cubins, kernel=kernel_filter, write_file=True)
        else:
            _dump_sass_sources(cmd, out_dir, tag=tag, cubins=cubins, kernel=kernel_filter)

    meta: dict[str, object] = {"mode": mode, "tag": tag, "cmd": cmd, "returncode": last_rc}
    if kernel_filter:
        meta["kernel"] = kernel_filter
    fl_val = env.get("ARGUS_FLUSH_L2", "0")
    if fl_val and fl_val != "0":
        meta["flush_l2"] = fl_val
    mstat_p = out_dir / f"{tag}_metrics.json"
    dropped: list[dict[str, str]] = []
    if mstat_p.exists():
        try:
            mstat = json.loads(mstat_p.read_text())
            for k in ("requested_metrics", "scheduled_metrics", "dropped_metrics"):
                if k in mstat:
                    meta[k] = mstat[k]
            dropped = list(mstat.get("dropped_metrics") or [])
        except json.JSONDecodeError:
            pass
    (out_dir / "argus_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # When invoked via sudo, hand ownership of out_dir, all files inside it, newly created
    # parent directories, and root-owned --manifest / --op-marks back to the non-root caller.
    chown_to_caller(out_dir, extra_dirs=missing_ancestors, extra_files=extra_chown_files,
                    existing_parent=existing_parent)

    strict = bool(kwargs.get("strict_metrics")) or os.environ.get("ARGUS_STRICT_METRICS") == "1"
    if dropped:
        desc = ", ".join(f"{d.get('metric', '?')} ({d.get('reason', 'dropped')})" for d in dropped)
        if strict or last_rc == 121:
            raise RuntimeError(f"argus capture aborted (--strict-metrics): {len(dropped)} metric(s) dropped in P=1: {desc}")
        import sys
        print(f"[argus] WARNING: {len(dropped)} requested metric(s) dropped in P=1: {desc}", file=sys.stderr)
    elif strict and last_rc == 121:
        raise RuntimeError("argus capture aborted (--strict-metrics): requested metrics exceeded P=1 pass budget")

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
