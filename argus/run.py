"""Minimal agent-first Run interface: raw arrays, UnitSight per-unit tensors, manifest, and SQL."""
from __future__ import annotations
import csv
import itertools
import json
import math
import re
import sqlite3
import struct
from pathlib import Path
from typing import Any
import numpy as np
from .pma import decode_pma, decode_pma_agg, parse_pma_range_slices, raw_pma_packets
from .lopdata import decode_units_bin, decode_lopdata_xor, stack_unit_series, UnitSeries

_SASS_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(.+?)\s*;(?:\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/)?")
_SASS_HI_RE = re.compile(r"^\s*/\*\s*0x([0-9a-fA-F]{16})\s*\*/\s*$")
_RANGE_NUM_RE = re.compile(r"_r(\d+)$")


def decode_sass_ctrl(hi: int | str) -> dict[str, int]:
    """Decode the upper 64-bit SASS control word (`sm_70`–`sm_120`, incl. Hopper `sm_90` & Blackwell `sm_100`).

    Bit layout of `hi` (bits `[127:64]` of the 128-bit instruction):
      - `ctl_stall`: `hi[44:41]` (`0..15`, fixed stall count `s0..s15`)
      - `ctl_yield`: `1` when yield hint is set (`hi[45] == 0`), `0` when no-yield (`hi[45] == 1`)
      - `ctl_wb`: write-barrier scoreboard `0..5` (`SB0..SB5`), or `-1` if none (`hi[48:46] == 7`)
      - `ctl_rb`: read-barrier scoreboard `0..5` (`SB0..SB5`), or `-1` if none (`hi[51:49] == 7`)
      - `ctl_wait_mask`: `hi[57:52]` (`0..63`, 6-bit wait mask for `SB0..SB5`)
    """
    val = int(hi, 16) if isinstance(hi, str) else int(hi)
    wb = (val >> 46) & 0x7
    rb = (val >> 49) & 0x7
    return {
        "ctl_stall": (val >> 41) & 0xF,
        "ctl_yield": 0 if ((val >> 45) & 0x1) else 1,
        "ctl_wb": wb if wb < 7 else -1,
        "ctl_rb": rb if rb < 7 else -1,
        "ctl_wait_mask": (val >> 52) & 0x3F,
    }


def _range_num(p: Path) -> int:
    m = _RANGE_NUM_RE.search(p.stem)
    return int(m.group(1)) if m else 0


def _sorted_range_files(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda p: (_range_num(p), p.name))


def parse_sass_text(text: str) -> list[dict[str, Any]]:
    """Parse `cuobjdump --dump-sass` text into deduplicated SASS rows with decoded 64-bit control words."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    cur_fn = "?"
    pending_row: dict[str, Any] | None = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Function :"):
            cur_fn = s.split(":", 1)[1].strip()
            pending_row = None
            continue
        if pending_row is not None:
            mh = _SASS_HI_RE.match(s)
            if mh:
                hi_hex = mh.group(1)
                pending_row["ctl_hex"] = hi_hex
                pending_row.update(decode_sass_ctrl(hi_hex))
                pending_row = None
                continue
        m = _SASS_RE.search(s)
        if m:
            off = int(m.group(1), 16)
            key = (cur_fn, off)
            if key in seen:
                pending_row = None
                continue
            seen.add(key)
            txt = " ".join(m.group(2).split())
            toks = txt.split()
            op = toks[1] if (toks and toks[0].startswith("@")) else (toks[0] if toks else "")
            row: dict[str, Any] = {
                "func": cur_fn, "pc_offset": off, "op": op, "text": txt, "hex": m.group(3) or "",
                "ctl_hex": "", "ctl_stall": None, "ctl_yield": None,
                "ctl_wb": None, "ctl_rb": None, "ctl_wait_mask": None,
            }
            rows.append(row)
            pending_row = row
        elif s:
            pending_row = None
    return rows


def parse_sass(path: str | Path) -> list[dict[str, Any]]:
    """Parse `cuobjdump --dump-sass` output file into deduplicated (func, pc_offset, op, text, hex)."""
    return parse_sass_text(Path(path).read_text(errors="replace"))


def _read_samples_csv(path: Path) -> dict[str, np.ndarray]:
    """Read PM/Range CSV preserving exact 64-bit integer nanosecond timestamps (zero float64 loss)."""
    with path.open(newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd, [])
        cols: list[list[str]] = [[] for _ in hdr]
        for row in rd:
            for i, v in enumerate(row):
                cols[i].append(v)
    out: dict[str, np.ndarray] = {}
    for name, vals in zip(hdr, cols):
        if name in ("idx", "t_start_ns", "t_end_ns"):
            out[name] = np.asarray([int(v) for v in vals], dtype=np.int64)
        else:
            out[name] = np.asarray([float(v) for v in vals], dtype=np.float64)
    return out


class Run:
    """Queryable handle over any Argus capture directory."""

    def __init__(self, path: str | Path, tag: str | None = None, arch: str = "auto"):
        self.dir = Path(path).resolve()
        self.arch = arch
        meta_p = self.dir / "argus_meta.json"
        self._meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        if tag:
            self.tag = tag
        elif "tag" in self._meta:
            self.tag = self._meta["tag"]
        else:
            lf = sorted(self.dir.glob("*_launches.jsonl"))
            pf = sorted(self.dir.glob("*_pma.bin"))
            cand = lf[0].name.replace("_launches.jsonl", "") if lf else (pf[0].name.replace("_pma.bin", "") if pf else "cap")
            self.tag = cand
        self._pc_cache: tuple[np.ndarray, dict, dict[int, str]] | None = None
        self._pc_agg_cache: tuple[np.ndarray, dict, dict[int, str], int] | None = None
        self._sass_cache: list[dict[str, Any]] | None = None
        self._roles_override: list[dict[str, Any]] | None = None
        self._units_cache: dict[Path, UnitSeries] = {}
        self._db: sqlite3.Connection | None = None
        self._loaded_tables: set[str] = set()
        self._schema_tables: set[str] = set()

    def launches(self) -> list[dict[str, Any]]:
        lf = self.dir / f"{self.tag}_launches.jsonl"
        if not lf.exists():
            return []
        return [json.loads(line) for line in lf.read_text().splitlines() if line.strip()]

    def raw_pma(self) -> np.ndarray:
        p = self.dir / f"{self.tag}_pma.bin"
        return raw_pma_packets(p) if p.exists() else np.empty((0, 32), dtype=np.uint8)

    def _pc_decode_inputs(self) -> tuple[
        Path,
        list[Path],
        str,
        list[dict[str, Any]],
        set[int] | None,
        list[tuple[int, int, int, str]] | None,
        dict[int, Path],
        list[dict[str, Any]],
        list[tuple[str, int, list[Path]]] | None,
    ]:
        p = self.dir / f"{self.tag}_pma.bin"
        csvs = _sorted_range_files(list(self.dir.glob(f"{self.tag}_pc_r*.csv")))
        csv_by_range = {_range_num(cf): cf for cf in csvs}
        pc_launches = [r for r in self.launches() if r.get("kind") == "pc"]

        # Resolve per-range kernel names (prefer launches.jsonl; fallback to CSV dominant func if '?')
        range_to_kernel: dict[int, str] = {}
        kernel_samples: dict[str, int] = {}
        kernel_csvs: dict[str, list[Path]] = {}
        for r in pc_launches:
            rid = int(r.get("range", 0))
            kn = str(r.get("kernel", "") or "")
            if (not kn or kn == "?") and rid in csv_by_range:
                kn = self._csv_dominant_func(csv_by_range[rid])
            if kn:
                range_to_kernel[rid] = kn
                kernel_samples[kn] = kernel_samples.get(kn, 0) + int(r.get("samples", 0) or 0)
                if rid in csv_by_range:
                    kernel_csvs.setdefault(kn, []).append(csv_by_range[rid])

        # Prefer explicit --kernel filter, else dominant (most-sampled) PC kernel — never blindly launches[0]
        meta_k = str(self._meta.get("kernel", "") or "")
        if meta_k and kernel_samples:
            matched_k = [k for k in kernel_samples if meta_k in k]
            kernel = max(matched_k, key=lambda k: kernel_samples[k]) if matched_k else meta_k
        elif kernel_samples:
            kernel = max(kernel_samples.keys(), key=lambda k: kernel_samples[k])
        else:
            kernel = next((r.get("kernel", "") for r in pc_launches if r.get("kernel")), "")

        all_sass_rows = self.sass()
        if kernel and all_sass_rows:
            exact_rows = [r for r in all_sass_rows if r["func"] == kernel]
            matched_rows = exact_rows if exact_rows else [r for r in all_sass_rows if kernel in r["func"]]
            use_rows = matched_rows if matched_rows else all_sass_rows
        else:
            use_rows = all_sass_rows
        sass_offs: set[int] | None = {r["pc_offset"] for r in use_rows} if use_rows else None

        range_slices: list[tuple[int, int, int, str]] | None = None
        ioctl_p = self.dir / f"{self.tag}_ioctl.log"
        if p.exists() and ioctl_p.exists():
            raw_sl = parse_pma_range_slices(ioctl_p, p.stat().st_size)
            if raw_sl:
                range_slices = [
                    (rid, s0, s1, range_to_kernel.get(rid, kernel))
                    for rid, s0, s1 in raw_sl
                ]

        launches_kernels: list[tuple[str, int, list[Path]]] | None = None
        if len(kernel_samples) >= 2:
            launches_kernels = [
                (kn, samp, kernel_csvs.get(kn, []))
                for kn, samp in sorted(kernel_samples.items(), key=lambda kv: -kv[1])
            ]

        return p, csvs, kernel, use_rows, sass_offs, range_slices, csv_by_range, all_sass_rows, launches_kernels

    @staticmethod
    def _csv_dominant_func(csv_path: Path) -> str:
        counts: dict[str, int] = {}
        try:
            with csv_path.open(newline="") as f:
                for row in csv.DictReader(f):
                    fn = (row.get("func") or "").strip()
                    if fn and fn != "?":
                        counts[fn] = counts.get(fn, 0) + int(row.get("samples", 1) or 1)
        except OSError:
            return ""
        return max(counts.keys(), key=lambda k: counts[k]) if counts else ""

    def pc(self) -> np.ndarray:
        """Return exact joint PC samples structured array (sm_id, gpc, tpc, warp, seq, pc, pc_offset, stall_key, not_issued, func_id)."""
        if self._pc_cache is None:
            if not (self.dir / f"{self.tag}_pma.bin").exists():
                self._pc_cache = (np.empty(0), {}, {})
            else:
                p, csvs, kernel, use_rows, sass_offs, r_sl, csv_by_r, all_sr, lk = self._pc_decode_inputs()
                self._pc_cache = decode_pma(
                    p, arch=self.arch, cupti_csv=csvs or None,
                    kernel=kernel, sass_offsets=sass_offs, sass_rows=use_rows or None,
                    range_slices=r_sl, cupti_csv_by_range=csv_by_r,
                    all_sass_rows=all_sr or None, launches_kernels=lk,
                )
        return self._pc_cache[0]

    def pc_agg(self) -> np.ndarray:
        """Return stream-aggregated PC samples structured array without materializing the raw per-sample array."""
        if self._pc_agg_cache is None:
            if not (self.dir / f"{self.tag}_pma.bin").exists():
                self._pc_agg_cache = (np.empty(0), {}, {}, 0)
            else:
                p, csvs, kernel, use_rows, sass_offs, r_sl, csv_by_r, all_sr, lk = self._pc_decode_inputs()
                self._pc_agg_cache = decode_pma_agg(
                    p, arch=self.arch, cupti_csv=csvs or None,
                    kernel=kernel, sass_offsets=sass_offs, sass_rows=use_rows or None,
                    range_slices=r_sl, cupti_csv_by_range=csv_by_r,
                    all_sass_rows=all_sr or None, launches_kernels=lk,
                )
        return self._pc_agg_cache[0]

    def stall_keymap(self) -> dict[int, str]:
        if self._pc_cache is not None:
            return self._pc_cache[2]
        if self._pc_agg_cache is None:
            self.pc_agg()
        return self._pc_agg_cache[2] if self._pc_agg_cache else {}

    def topology(self) -> dict[str, Any]:
        if self._pc_cache is not None:
            raw_topo = self._pc_cache[1]
        else:
            if self._pc_agg_cache is None:
                self.pc_agg()
            raw_topo = self._pc_agg_cache[1] if self._pc_agg_cache else {}
        base = {k: v for k, v in raw_topo.items() if not k.startswith("_")} if raw_topo else {}
        if not base:
            return base
        active_sms = int(base.get("num_sms", 0))
        active_per_gpc = list(base.get("sms_per_gpc", []))
        base["num_sms_active"] = active_sms
        base["sms_per_gpc_active"] = active_per_gpc

        # Derive physical chip floorsweep (sms_per_gpc_present / num_sms_present) from:
        # 1) manifest["floorsweep"]["sms_per_gpc_present"], 2) SM LOPDATA valid_slots if units exist,
        # 3) CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT recorded in launches.jsonl.
        present_per_gpc: list[int] | None = None
        man = self.manifest()
        fs = man.get("floorsweep", {}) if isinstance(man, dict) else {}
        if isinstance(fs, dict) and isinstance(fs.get("sms_per_gpc_present"), list):
            present_per_gpc = [int(x) for x in fs["sms_per_gpc_present"]]
        elif isinstance(man, dict) and isinstance(man.get("sms_per_gpc_present"), list):
            present_per_gpc = [int(x) for x in man["sms_per_gpc_present"]]

        if present_per_gpc is None:
            slots_per_gpc = int(base.get("slots_per_gpc", 0))
            max_gpcs = int(base.get("num_gpcs", 0))
            u = self.units()
            if u and slots_per_gpc > 0 and max_gpcs > 0:
                sm_c = next((c for c in u.counters if c.unit_domain in ("sm", "l1tex") and len(c.valid_slots) > 0), None)
                if sm_c is not None:
                    counts = np.bincount(sm_c.valid_slots // slots_per_gpc, minlength=max_gpcs)
                    present_per_gpc = [int(x) for x in counts[:max_gpcs]]

        present_sms = 0
        if present_per_gpc is not None:
            present_sms = int(sum(present_per_gpc))
        else:
            for r in self.launches():
                v = int(r.get("num_sms_present", 0) or 0)
                if v > 0:
                    present_sms = v
                    break
            if present_sms == 0:
                present_sms = active_sms
            if present_sms == active_sms and active_per_gpc:
                present_per_gpc = list(active_per_gpc)

        base["num_sms_present"] = present_sms
        base["stranded_sms"] = max(0, present_sms - active_sms)
        if present_per_gpc is not None:
            base["sms_per_gpc_present"] = present_per_gpc
            if len(present_per_gpc) == len(active_per_gpc):
                base["stranded_per_gpc"] = [max(0, p - a) for p, a in zip(present_per_gpc, active_per_gpc)]
        return base

    def samples(self, range_idx: int | None = None, *, launch: int | None = None) -> dict[str, np.ndarray]:
        """Return exact-int64-timestamped aggregate metrics as dict[str, np.ndarray].

        Stacks all ranges `r0 .. r{N-1}` along axis 0 by default (adding a `range` int64 column),
        or loads a single launch when `range_idx` / `launch` is specified (negative indices such as
        `-1` select from the end of available captured ranges, matching `floors()`).
        """
        if range_idx is None and launch is not None:
            range_idx = launch
        files: list[Path] = []
        for pat in (f"{self.tag}_pm_r*.csv", f"{self.tag}_range_r*.csv"):
            files.extend(self.dir.glob(pat))
        files = _sorted_range_files(files)
        if not files:
            return {}
        if range_idx is not None:
            if range_idx < 0:
                if -len(files) <= range_idx < 0:
                    target = files[range_idx]
                    rid = _range_num(target)
                    d = _read_samples_csv(target)
                    if d:
                        n = len(next(iter(d.values())))
                        d["range"] = np.full(n, rid, dtype=np.int64)
                    return d
                avail = [_range_num(f) for f in files]
                raise IndexError(
                    f"Range index {range_idx} out of range for {len(files)} samples file(s) in {self.dir}; available: {avail}"
                )
            for f in files:
                if _range_num(f) == range_idx:
                    d = _read_samples_csv(f)
                    if d:
                        n = len(next(iter(d.values())))
                        d["range"] = np.full(n, range_idx, dtype=np.int64)
                    return d
            raise FileNotFoundError(f"No samples CSV for range {range_idx} in {self.dir}")
        if len(files) == 1:
            d = _read_samples_csv(files[0])
            if d:
                n = len(next(iter(d.values())))
                d["range"] = np.full(n, _range_num(files[0]), dtype=np.int64)
            return d

        parts: list[tuple[int, dict[str, np.ndarray]]] = []
        all_cols: list[str] = []
        for f in files:
            d = _read_samples_csv(f)
            if not d:
                continue
            parts.append((_range_num(f), d))
            for k in d.keys():
                if k not in all_cols:
                    all_cols.append(k)
        if not parts:
            return {}
        out: dict[str, np.ndarray] = {}
        total_rows = sum(len(next(iter(d.values()))) for _, d in parts)
        out["idx"] = np.arange(total_rows, dtype=np.int64)
        out["range"] = np.concatenate([np.full(len(next(iter(d.values()))), rid, dtype=np.int64) for rid, d in parts])
        for col in all_cols:
            if col in ("idx", "range"):
                continue
            is_int = col in ("t_start_ns", "t_end_ns")
            chunks = []
            for _, d in parts:
                n = len(next(iter(d.values())))
                if col in d:
                    chunks.append(d[col])
                else:
                    chunks.append(np.zeros(n, dtype=np.int64) if is_int else np.full(n, np.nan, dtype=np.float64))
            out[col] = np.concatenate(chunks)
        return out

    def units(self, range_idx: int | str | None = None, *, metric: str | None = None,
              launch: int | None = None) -> Any:
        """Return UnitSight per-unit counter tensors (UnitSeries), or a single UnitCounter if given a metric name.

        Stacks all ranges `r0 .. r{N-1}` along axis 0 by default (e.g. shape `(N, U)` for N range launches),
        or selects a single launch when `range_idx` / `launch` is provided (negative indices such as `-1`
        select from the end of available captured ranges, matching `floors()`).

        Examples:
            run.units()                                   -> stacked UnitSeries across all launches
            run.units(-1) / run.units(launch=-1)          -> UnitSeries for last captured launch
            run.units(0) / run.units(launch=0)            -> UnitSeries for launch 0
            run.units("sm__cycles_elapsed.sum")           -> UnitCounter stacked across all launches
            run.units("sm__cycles_elapsed.sum", launch=-1)-> UnitCounter for last captured launch
        """
        if isinstance(range_idx, str):
            metric = range_idx
            range_idx = launch
        elif range_idx is None and launch is not None:
            range_idx = launch

        series: UnitSeries | None = None
        ufiles = _sorted_range_files(list(self.dir.glob(f"{self.tag}_units_r*.bin")))
        if ufiles:
            if range_idx is not None:
                if range_idx < 0:
                    if not (-len(ufiles) <= range_idx < 0):
                        avail = [_range_num(f) for f in ufiles]
                        raise IndexError(
                            f"Range index {range_idx} out of range for {len(ufiles)} units file(s) in {self.dir}; available: {avail}"
                        )
                    target = ufiles[range_idx]
                    rid = _range_num(target)
                else:
                    matches = [f for f in ufiles if _range_num(f) == range_idx]
                    if not matches:
                        raise FileNotFoundError(f"No units file for range {range_idx}")
                    target = matches[0]
                    rid = range_idx
                series = self._units_cache.get(target)
                if series is None:
                    series = decode_units_bin(target)
                    series.range_idx = np.full(len(series.t_start_ns), rid, dtype=np.int64)
                    self._units_cache[target] = series
            elif len(ufiles) == 1:
                target = ufiles[0]
                series = self._units_cache.get(target)
                if series is None:
                    series = decode_units_bin(target)
                    series.range_idx = np.full(len(series.t_start_ns), _range_num(target), dtype=np.int64)
                    self._units_cache[target] = series
            else:
                stack_key = self.dir / f"__stacked_{self.tag}_{len(ufiles)}"
                series = self._units_cache.get(stack_key)
                if series is None:
                    decoded = []
                    rids = []
                    for f in ufiles:
                        rid_i = _range_num(f)
                        s_i = self._units_cache.get(f)
                        if s_i is None:
                            s_i = decode_units_bin(f)
                            s_i.range_idx = np.full(len(s_i.t_start_ns), rid_i, dtype=np.int64)
                            self._units_cache[f] = s_i
                        decoded.append(s_i)
                        rids.append(rid_i)
                    series = stack_unit_series(decoded, rids)
                    self._units_cache[stack_key] = series
        else:
            # Fallback: raw cdi_init/cdi_post pair
            inits = _sorted_range_files(list(self.dir.glob(f"{self.tag}_cdi_init_r*.bin")))
            posts = _sorted_range_files(list(self.dir.glob(f"{self.tag}_cdi_post_r*.bin")))
            if inits and posts:
                pairs = [
                    (init_f, post_f, _range_num(post_f))
                    for init_f, post_f in zip(inits, posts)
                ]
                if range_idx is not None:
                    if range_idx < 0:
                        if not (-len(pairs) <= range_idx < 0):
                            avail = [r for _, _, r in pairs]
                            raise IndexError(
                                f"Range index {range_idx} out of range for {len(pairs)} CDI file(s) in {self.dir}; available: {avail}"
                            )
                        init_t, post_t, rid_t = pairs[range_idx]
                    else:
                        matched_p = [x for x in pairs if x[2] == range_idx]
                        if not matched_p:
                            raise FileNotFoundError(f"No units file for range {range_idx}")
                        init_t, post_t, rid_t = matched_p[0]
                else:
                    init_t, post_t, rid_t = pairs[0]
                series = self._units_cache.get(post_t)
                if series is None:
                    series = decode_lopdata_xor(init_t, post_t)
                    series.range_idx = np.full(len(series.t_start_ns), rid_t, dtype=np.int64)
                    self._units_cache[post_t] = series
        if metric is not None:
            if series is None:
                raise KeyError(f"No units data available in {self.dir} for metric {metric!r}")
            try:
                return series[metric]
            except KeyError as exc:
                for d in self.dropped_metrics():
                    dm = d.get("metric", "")
                    if dm == metric or metric in dm:
                        raise KeyError(
                            f"Counter {metric!r} was requested but dropped during capture "
                            f"({d.get('reason', 'unscheduled')}); pass --allow-replay or split into separate P=1 captures"
                        ) from exc
                raise
        return series

    def _metrics_status(self) -> dict[str, Any]:
        mp = self.dir / f"{self.tag}_metrics.json"
        if mp.exists():
            try:
                return json.loads(mp.read_text())
            except (OSError, json.JSONDecodeError):
                pass
        return {
            k: self._meta[k]
            for k in ("requested_metrics", "scheduled_metrics", "dropped_metrics")
            if k in self._meta
        }

    def dropped_metrics(self) -> list[dict[str, str]]:
        """Return metrics requested for capture that could not be scheduled (e.g. exceeded P=1 mux)."""
        raw = self._metrics_status().get("dropped_metrics", [])
        return list(raw) if isinstance(raw, list) else []

    def per_sm(self, metric: str, range_idx: int | None = None, *, launch: int | None = None) -> np.ndarray:
        """Return a canonical `(T, N_sm)` float64 per-SM array (e.g. `(T, 148)` on B200) for any SM-hierarchy metric.

        Automatically normalizes across physical unit domains using exact LOPDATA `valid_slots`:
        - `sm` / `l1tex` (`N_sm` units): returned as `(T, N_sm)` float64.
        - `smsp` (`4 * N_sm` units, e.g. `sm__pipe_tensor_cycles_active.sum` with 592 SMSPs):
          sums each SM's 4 SMSP slots (`smsp_slot // 4 == sm_slot`) and divides by `per_sm_divisor` (`4.0`).
        - `tpc` (`N_sm // 2` units, e.g. `sm__cycles_elapsed.sum` with 74 TPCs, `scale=2.0`):
          broadcasts each TPC to its 2 SMs (`sm_slot // 2 == tpc_slot`) divided by `2.0`, preserving
          exact per-SM cycles and exact total sum (`per_sm.sum(axis=1) == units.values.sum(axis=1)`).
        """
        u = self.units(range_idx=range_idx, launch=launch)
        if u is None:
            raise KeyError(f"No units data available in {self.dir} for metric {metric!r}")
        c = u[metric]
        vals = np.asarray(c.values, dtype=np.float64)
        dom = c.unit_domain
        if dom in ("sm", "l1tex"):
            return vals
        if dom not in ("smsp", "tpc"):
            raise ValueError(
                f"Metric {c.metric!r} has unit_domain={dom!r} (not sm/l1tex/smsp/tpc); use run.units({metric!r}) directly"
            )

        # Find canonical physical SM slot ordering from an sm/l1tex counter in the same series when available
        ref_sm = next((x for x in u.counters if x.unit_domain in ("sm", "l1tex") and len(x.valid_slots) > 0), None)
        T, U = vals.shape
        if dom == "smsp":
            div = float(c.per_sm_divisor) if c.per_sm_divisor > 0 else 4.0
            if ref_sm is not None and len(c.valid_slots) == U:
                sm_slots = ref_sm.valid_slots
                slot_to_idx = {int(s): i for i, s in enumerate(sm_slots.tolist())}
                parent = [slot_to_idx.get(int(sl) // 4, -1) for sl in c.valid_slots.tolist()]
                if all(p >= 0 for p in parent):
                    out = np.zeros((T, len(sm_slots)), dtype=np.float64)
                    np.add.at(out, (slice(None), np.asarray(parent, dtype=np.intp)), vals)
                    return out / div
            if U % 4 == 0:
                return vals.reshape(T, U // 4, 4).sum(axis=-1) / div
            raise ValueError(f"Cannot reduce {U} SMSP units for {c.metric!r} into per-SM shape")

        # dom == "tpc"
        if ref_sm is not None and len(c.valid_slots) == U:
            tpc_slot_to_idx = {int(s): i for i, s in enumerate(c.valid_slots.tolist())}
            src = [tpc_slot_to_idx.get(int(sl) // 2, -1) for sl in ref_sm.valid_slots.tolist()]
            if all(i >= 0 for i in src):
                return vals[:, np.asarray(src, dtype=np.intp)] / 2.0
        return np.repeat(vals / 2.0, 2, axis=1)

    _INLINE_ROLE_RANGE_RE = re.compile(
        r"^(?P<w>[wW])?(?P<lo>0[xX][0-9a-fA-F]+|\d+)(?:\s*(?:-|\.\.)\s*(?P<w2>[wW])?(?P<hi>0[xX][0-9a-fA-F]+|\d+))?$"
    )

    @staticmethod
    def _is_scalar_pc(v: Any) -> bool:
        return (isinstance(v, int) and not isinstance(v, bool)) or isinstance(v, str)

    @classmethod
    def _split_inline_role_body(cls, body: str) -> tuple[re.Match[str], str] | None:
        if ":" not in body:
            return None
        left, right = body.split(":", 1)
        ls, rs = left.strip(), right.strip()
        ml = cls._INLINE_ROLE_RANGE_RE.match(ls)
        mr = cls._INLINE_ROLE_RANGE_RE.match(rs)
        if ml and rs:
            return ml, rs
        if mr and ls:
            return mr, ls
        return None

    @classmethod
    def _parse_inline_roles(cls, spec: str) -> list[dict[str, Any]]:
        """Parse inline role specs like `'0-7:D,8-11:ML'`, `'kmin@0-7:D,kmin@8-11:ML'`, or `'0x0250-0x2140:D,0x4750-0x6040:M'`."""
        s = spec.strip()
        if not s:
            raise ValueError("Empty inline role spec")
        out: list[dict[str, Any]] = []
        for raw_tok in re.split(r"[,;]", s):
            tok = raw_tok.strip()
            if not tok:
                continue
            fn = ""
            parsed: tuple[re.Match[str], str] | None = None
            if "@" in tok:
                a, b = tok.split("@", 1)
                a, b = a.strip(), b.strip()
                pb = cls._split_inline_role_body(b)
                if pb is not None and a:
                    fn, parsed = a, pb
                else:
                    pa = cls._split_inline_role_body(a)
                    if pa is not None and b:
                        fn, parsed = b, pa
            else:
                parsed = cls._split_inline_role_body(tok)
            if parsed is None:
                raise ValueError(
                    f"Invalid inline role token {tok!r}; expected '[func@]<range>:<role>' or '[func@]<role>:<range>'"
                )
            rm, rname = parsed
            lo_s = rm.group("lo")
            hi_s = rm.group("hi") or lo_s
            has_w = bool(rm.group("w") or rm.group("w2"))
            has_hex = lo_s.lower().startswith("0x") or hi_s.lower().startswith("0x")
            lo = int(lo_s, 0)
            hi = int(hi_s, 0)
            if lo > hi:
                raise ValueError(f"Role {rname!r} range start {lo} > end {hi}")
            is_warp = has_w or (
                not has_hex
                and 0 <= lo <= hi < 64
                and not (hi >= 16 and (lo % 16 == 0) and (hi % 16 == 0))
            )
            entry: dict[str, Any] = (
                {"name": rname, "warp_start": lo, "warp_end": hi}
                if is_warp
                else {"name": rname, "pc_start": lo, "pc_end": hi}
            )
            if fn:
                entry["func"] = fn
            out.append(entry)
        if not out:
            raise ValueError(f"No role intervals found in {spec!r}")
        return out

    @classmethod
    def _normalize_roles(cls, roles: Any) -> list[dict[str, Any]]:
        """Normalize PC/warp-role specs (file path, inline spec/JSON, dict of single/multi intervals, or list of dicts)."""
        if isinstance(roles, Path):
            roles = json.loads(roles.read_text())
        elif isinstance(roles, str):
            st = roles.strip()
            p = Path(roles)
            if p.is_file():
                roles = json.loads(p.read_text())
            elif st.startswith("{") or st.startswith("["):
                roles = json.loads(st)
            else:
                return cls._parse_inline_roles(st)

        def _append_interval(out: list[dict[str, Any]], name: str, iv: Any, default_func: str = "") -> None:
            if isinstance(iv, dict):
                ws = iv.get("warp_start")
                we = iv.get("warp_end")
                ps = iv.get("pc_start", iv.get("start"))
                pe = iv.get("pc_end", iv.get("end"))
                if ws is not None and we is not None:
                    item: dict[str, Any] = {"name": name, "warp_start": int(ws), "warp_end": int(we)}
                elif ps is not None and pe is not None:
                    item = {"name": name, "pc_start": ps, "pc_end": pe}
                else:
                    raise ValueError(
                        f"Role {name!r} dict must contain pc_start/pc_end (or start/end) or warp_start/warp_end, got {iv!r}"
                    )
                fn = iv.get("func", default_func)
                if fn:
                    item["func"] = str(fn)
                out.append(item)
            elif isinstance(iv, (tuple, list)) and len(iv) >= 2 and cls._is_scalar_pc(iv[0]) and cls._is_scalar_pc(iv[1]):
                item = {"name": name, "pc_start": iv[0], "pc_end": iv[1]}
                fn = iv[2] if len(iv) >= 3 and iv[2] else default_func
                if fn:
                    item["func"] = str(fn)
                out.append(item)
            else:
                raise ValueError(f"Role {name!r} interval must be (pc_start, pc_end[, func]) or dict, got {iv!r}")

        norm: list[dict[str, Any]] = []
        if isinstance(roles, dict):
            # Support wrapper JSONs like {"roles": ...} or {"regions": ...}
            for wrap_k in ("roles", "regions"):
                if wrap_k in roles and len(roles) <= 3:
                    wv = roles[wrap_k]
                    if isinstance(wv, dict) or (isinstance(wv, list) and not (len(wv) >= 2 and cls._is_scalar_pc(wv[0]) and cls._is_scalar_pc(wv[1]))):
                        return cls._normalize_roles(wv)
            for name, bounds in roles.items():
                nm = str(name)
                if isinstance(bounds, dict):
                    _append_interval(norm, nm, bounds)
                elif isinstance(bounds, (tuple, list)):
                    if len(bounds) >= 2 and cls._is_scalar_pc(bounds[0]) and cls._is_scalar_pc(bounds[1]):
                        _append_interval(norm, nm, bounds)
                    else:
                        for iv in bounds:
                            _append_interval(norm, nm, iv)
                else:
                    raise ValueError(f"Role {name!r} bounds must be (pc_start, pc_end[, func]) or list of intervals, got {bounds!r}")
        elif isinstance(roles, list):
            for item in roles:
                if not isinstance(item, dict):
                    raise ValueError(f"Each role entry must be a dict, got {item!r}")
                nm = str(item.get("name", item.get("role", "")))
                fn = str(item.get("func", ""))
                ivs = item.get("ranges", item.get("intervals"))
                if isinstance(ivs, list):
                    for iv in ivs:
                        _append_interval(norm, nm, iv, default_func=fn)
                else:
                    _append_interval(norm, nm, item, default_func=fn)
        else:
            raise TypeError(f"roles must be dict, list[dict], inline spec, or JSON path, got {type(roles).__name__}")
        return norm

    def set_pc_roles(self, roles: dict[str, Any] | list[dict[str, Any]] | str | Path) -> "Run":
        """Register PC-offset or warp-slot role intervals to populate `pc.role`, `pc_agg.role`, and the `roles` SQL table.

        Accepts:
        - Inline spec string: `'0-7:D,8-11:ML'` (warp slots), `'kmin@0-7:D,kmin@8-11:ML'` (scoped to kernels matching `kmin`), or `'0x0250-0x2140:D,0x4750-0x6040:M'` (PC offsets)
        - `dict[str, list[(pc_start, pc_end)]]`: multiple disjoint intervals per role, e.g.:
          `r.set_pc_roles({'D': [(0x0250, 0x2140), (0x21d0, 0x4480)], 'M': [(0x4750, 0x6040)], 'L': [(0x6040, 0x7000)]})`
        - `dict[str, (pc_start, pc_end[, func])]`: single interval per role
        - `list[dict]`: `[{"name": ..., "pc_start": ..., "pc_end": ...}]` or `[{"name": ..., "warp_start": ..., "warp_end": ...}]`
        - `str | Path`: path to a JSON file in any of the above formats (or inline JSON string)
        """
        self._roles_override = self._normalize_roles(roles)
        if self._db is not None:
            for vw in ("pc_sass", "pc_sass_by_role"):
                if vw in self._loaded_tables or vw in self._schema_tables:
                    self._db.execute(f"DROP TABLE IF EXISTS {vw}")
                    self._loaded_tables.discard(vw)
                    self._schema_tables.discard(vw)
            for tbl in ("pc", "pc_agg", "roles"):
                if tbl in self._loaded_tables or tbl in self._schema_tables:
                    self._db.execute(f"DROP TABLE IF EXISTS {tbl}")
                    self._loaded_tables.discard(tbl)
                    self._schema_tables.discard(tbl)
        return self

    def label_roles(self, roles: dict[str, Any] | list[dict[str, Any]] | str | Path) -> "Run":
        """Alias for `set_pc_roles(...)`."""
        return self.set_pc_roles(roles)

    def sass(self) -> list[dict[str, Any]]:
        if self._sass_cache is not None:
            return self._sass_cache
        p = self.dir / "sass.txt"
        if p.exists():
            self._sass_cache = parse_sass(p)
            return self._sass_cache
        if list(self.dir.glob(f"{self.tag}_mod*.cubin")) or list(self.dir.glob("*_mod*.cubin")):
            from .capture import disassemble_sass_sources
            kernel = str(self._meta.get("kernel", "") or "")
            txt = disassemble_sass_sources([], self.dir, tag=self.tag, kernel=kernel, write_file=True)
            if txt:
                self._sass_cache = parse_sass_text(txt)
                return self._sass_cache
        self._sass_cache = []
        return self._sass_cache

    def manifest(self) -> dict[str, Any]:
        p = self.dir / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def _available_range_ids(self) -> list[int]:
        u_all = self.units()
        if u_all is not None and u_all.range_idx is not None and len(u_all.range_idx):
            return sorted({int(x) for x in u_all.range_idx.tolist()})
        s_all = self.samples()
        if s_all and "range" in s_all and len(s_all["range"]):
            return sorted({int(x) for x in s_all["range"].tolist()})
        return sorted({int(r.get("range", 0)) for r in self.launches() if r.get("kind") in ("range", "pm")})

    @staticmethod
    def _match_kernel(kernel_name: str, pattern: str | re.Pattern[str]) -> bool:
        if isinstance(pattern, re.Pattern):
            return bool(pattern.search(kernel_name))
        if pattern == kernel_name or pattern in kernel_name:
            return True
        try:
            return bool(re.search(pattern, kernel_name))
        except re.error:
            return False

    def _range_kernel_map(self) -> dict[int, str]:
        out: dict[int, str] = {}
        for r in self.launches():
            if r.get("kind") in ("range", "pm") and "range" in r:
                out[int(r["range"])] = str(r.get("kernel", "") or "")
        return out

    def _filter_range_ids_by_kernel(self, rids: list[int], kernel: str | re.Pattern[str]) -> list[int]:
        kmap = self._range_kernel_map()
        return [rid for rid in rids if rid in kmap and self._match_kernel(kmap[rid], kernel)]

    def range_indices(
        self,
        kernel: str | re.Pattern[str] | None = None,
        *,
        skip: int = 0,
    ) -> list[int]:
        """Return sorted captured `range_idx` integers (optionally filtered by `kernel` and skipping `skip` initial matches)."""
        rids = self._available_range_ids()
        if kernel is not None and kernel != "":
            rids = self._filter_range_ids_by_kernel(rids, kernel)
        return rids[skip:] if skip > 0 else list(rids)

    def floors_all(
        self,
        *,
        skip: int = 0,
        kernel: str | re.Pattern[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return per-range `floors(rid)` dicts for every captured range (optionally filtered by `kernel` and skipping initial warmup ranges)."""
        rids = self._available_range_ids()
        if not rids:
            raise FileNotFoundError(f"No samples or units data available in {self.dir}")
        if kernel is not None and kernel != "":
            rids = self._filter_range_ids_by_kernel(rids, kernel)
        sel = rids[skip:] if skip > 0 else rids
        return [self.floors(rid) for rid in sel]  # type: ignore[misc]

    @staticmethod
    def _apply_manifest_floors(
        out: dict[str, Any],
        man: dict[str, Any],
        mf: dict[str, Any],
        dram_rd: float | None,
        xbar_rd: float | None,
        l2_rd: float | None,
    ) -> None:
        if not mf:
            return
        out["manifest_floors"] = dict(mf)

        def _pick_pos(keys: tuple[str, ...]) -> float | None:
            for k in keys:
                v = mf.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                    return float(v)
            return None

        d_star = _pick_pos(("d_star_bytes", "d_star_dag_bytes", "dram_read_floor_bytes", "dram_floor_bytes", "d_star"))
        l2_star = _pick_pos(("l2_star_bytes", "l2_star_dag_bytes", "l2_read_floor_bytes", "l2_floor_bytes", "l2_star"))
        xbar_star = _pick_pos(("xbar_star_bytes", "xbar_read_floor_bytes", "l1tex_read_floor_bytes"))
        mc_raw = mf.get("mc_mode", man.get("mc_mode", 0))
        is_multicast = (
            (isinstance(mc_raw, (int, float)) and not isinstance(mc_raw, bool) and mc_raw >= 1)
            or bool(mf.get("multicast"))
        )

        if d_star is not None:
            out["d_star_bytes"] = d_star
            if dram_rd is not None:
                out["d_star_ratio"] = dram_rd / d_star
                out["l2_warm_entry"] = bool(dram_rd < 0.5 * d_star)
        if xbar_star is not None:
            out["xbar_star_bytes"] = xbar_star
            if xbar_rd is not None:
                out["xbar_star_ratio"] = xbar_rd / xbar_star
        if l2_star is not None:
            out["l2_star_bytes"] = l2_star
            if xbar_rd is not None:
                out["xbar_read_ratio"] = xbar_rd / l2_star
            if l2_rd is not None:
                out["lts_read_ratio"] = l2_rd / l2_star
            if l2_rd is not None:
                out["l2_star_ratio"] = l2_rd / l2_star
                out["l2_star_metric"] = "lts__t_sectors_srcunit_tex_op_read.sum"
            elif is_multicast:
                out["l2_star_ratio"] = None
                out["l2_star_metric"] = None
            elif xbar_rd is not None:
                out["l2_star_ratio"] = xbar_rd / l2_star
                out["l2_star_metric"] = "l1tex__m_xbar2l1tex_read_bytes.sum"

    def floors(
        self,
        range_idx: int | str | None = -1,
        *,
        launch: int | None = None,
        skip: int = 0,
        kernel: str | re.Pattern[str] | None = None,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Return a normalized 3-floor summary dict (or list of dicts when `range_idx` is `"all"` or `None`).

        Args:
            range_idx:
                - `int` (default `-1` = last launch): single captured range ID (negative indices index available ranges;
                  when `kernel` is set, indexes into the filtered list of matching launches).
                - `"all"` or `None`: return `list[dict]` across all matching ranges (equivalent to `floors_all(skip=skip, kernel=kernel)`).
                - `"avg"` / `"mean"` or `"median"`: aggregate across all matching ranges (after `skip` warmup ranges).
                - `"sum"`: sum additive counters (`wall_us`, `dram_*_bytes`, `xbar_read_bytes`, `l2_*_bytes`,
                  `tc_cycles_sm_sum`, `active_cycles_sm_sum`, `active_cycles_max_sm`, ...) across all matching ranges
                  after `skip` and recompute cycle-weighted `cmfu_*`, `skew`, `d_star_ratio`, `l2_star_ratio`, and
                  `l2_warm_entry` against the step manifest (for multi-launch heterogeneous DAGs such as Fwd+Bwd).
            launch: Explicit range index alias for `range_idx`.
            skip: Number of initial warmup ranges to drop when aggregating (`"avg"`/`"median"`/`"sum"`) or listing (`"all"`/`None`).
            kernel: Optional kernel name filter (exact string, substring, regex string, or compiled `re.Pattern`)
                matched against `launches.kernel` (e.g., `r.floors("all", kernel="kmin")`, `r.floors("sum", kernel="kmin")`,
                or `r.floors(-1, kernel="kmin")` to isolate the target kernel in multi-kernel PyTorch / FX captures).

        Cycle MFU notes (CUPTI AutoRange boundary on fast kernels):
            - `cmfu_slowest_sm = tc_cycles_sm_sum / (num_sms * active_cycles_max_sm)` uses `sm__cycles_active.sum`
              (NOT `sm__cycles_elapsed.sum`), making it the CUPTI-boundary-free end-to-end kernel Cycle MFU for
              persistent kernels (equals `(tc_cycles_sm_sum / active_sms) / active_cycles_max_sm` when all SMs are
              resident; `cmfu_slowest_active_sm` isolates active-SM skew when SMs are stranded).
            - `cmfu_elapsed = tc_cycles_sm_sum / elapsed_cycles_sm_sum` includes CUPTI AutoRange prologue/epilogue
              serialization idle clocks (`cupti_boundary_idle_cycles = elapsed_cycles_max_sm - active_cycles_max_sm`,
              typically ~80-150 us on B200) where 0 warps are resident, depressing `cmfu_elapsed` on sub-ms kernels.
            - `l2_warm_entry` is `True` when `d_star_bytes > 0` and `dram_read_bytes < 0.5 * d_star_bytes` (use
              `--flush-l2`, `--flush-l2-each-range` for multi-iteration <=L2 workloads, or `argus.flush_l2()`
              before `cudaProfilerStart()` for cold DRAM floors).
        """
        if launch is None and range_idx is None:
            return self.floors_all(skip=skip, kernel=kernel)

        if launch is None and isinstance(range_idx, str):
            mode = range_idx.lower().strip()
            if mode == "all":
                return self.floors_all(skip=skip, kernel=kernel)
            if mode not in ("avg", "mean", "median", "sum"):
                raise ValueError(f"Unknown range_idx aggregation {range_idx!r}; expected int, None, 'all', 'avg', 'mean', 'median', or 'sum'")
            rows = self.floors_all(skip=skip, kernel=kernel)
            if not rows:
                if kernel is not None and kernel != "":
                    avail = sorted({k for k in self._range_kernel_map().values() if k})
                    raise ValueError(
                        f"No ranges matching kernel={kernel!r} after skip={skip} in {self.dir}; "
                        f"available kernels: {avail}"
                    )
                raise ValueError(f"No ranges remaining after skip={skip} in {self.dir}")
            kernels = [r["kernel"] for r in rows if "kernel" in r]
            if mode == "sum":
                agg_out: dict[str, Any] = {
                    "agg": "sum",
                    "num_ranges": len(rows),
                    "range_indices": [int(r["range_idx"]) for r in rows],
                }
                if kernels:
                    agg_out["kernel"] = kernels[0] if len(set(kernels)) == 1 else kernels
                num_sms_vals = [int(r["num_sms"]) for r in rows if "num_sms" in r]
                if num_sms_vals:
                    agg_out["num_sms"] = max(num_sms_vals)
                act_sms_vals = [int(r["active_sms"]) for r in rows if "active_sms" in r]
                if act_sms_vals:
                    agg_out["active_sms"] = max(act_sms_vals)
                for ak in (
                    "wall_us",
                    "tc_cycles_sm_sum", "active_cycles_sm_sum", "elapsed_cycles_sm_sum",
                    "active_cycles_max_sm", "elapsed_cycles_max_sm", "cupti_boundary_idle_cycles",
                    "dram_read_bytes", "dram_write_bytes",
                    "xbar_read_bytes", "xbar_write_bytes",
                    "l2_read_bytes", "l2_write_bytes", "l2_red_bytes",
                ):
                    vals = [float(r[ak]) for r in rows if ak in r and isinstance(r[ak], (int, float)) and not isinstance(r[ak], bool)]
                    if vals:
                        agg_out[ak] = float(sum(vals))
                tc_sum = agg_out.get("tc_cycles_sm_sum")
                active_sum = agg_out.get("active_cycles_sm_sum")
                elapsed_sum = agg_out.get("elapsed_cycles_sm_sum")
                if tc_sum is not None and active_sum is not None and active_sum > 0:
                    agg_out["cmfu_active"] = tc_sum / active_sum
                if tc_sum is not None and elapsed_sum is not None and elapsed_sum > 0:
                    agg_out["cmfu_elapsed"] = tc_sum / elapsed_sum
                if tc_sum is not None:
                    slow_denom = 0.0
                    slow_ok = True
                    for r in rows:
                        ns = r.get("num_sms")
                        dm = r.get("active_cycles_max_sm")
                        if not (dm and dm > 0):
                            dm = r.get("elapsed_cycles_max_sm")
                        if ns and dm and dm > 0:
                            slow_denom += float(ns) * float(dm)
                        else:
                            slow_ok = False
                            break
                    if slow_ok and slow_denom > 0:
                        agg_out["cmfu_slowest_sm"] = tc_sum / slow_denom
                    act_denom = 0.0
                    act_ok = True
                    for r in rows:
                        ans = r.get("active_sms")
                        adm = r.get("active_cycles_max_sm")
                        if ans and adm and adm > 0:
                            act_denom += float(ans) * float(adm)
                        else:
                            act_ok = False
                            break
                    if act_ok and act_denom > 0:
                        agg_out["cmfu_slowest_active_sm"] = tc_sum / act_denom
                        if active_sum is not None:
                            agg_out["skew"] = 1.0 - active_sum / act_denom
                if "xbar_read_bytes" in agg_out and active_sum is not None and active_sum > 0:
                    agg_out["xbar_bytes_per_clk_sm"] = agg_out["xbar_read_bytes"] / active_sum
                sum_wall = agg_out.get("wall_us")
                sum_dr = agg_out.get("dram_read_bytes")
                sum_dw = agg_out.get("dram_write_bytes")
                if sum_wall is not None and sum_wall > 0:
                    if sum_dr is not None:
                        agg_out["dram_read_tbs"] = sum_dr / (sum_wall * 1e6)
                    if sum_dw is not None:
                        agg_out["dram_write_tbs"] = sum_dw / (sum_wall * 1e6)
                    if sum_dr is not None or sum_dw is not None:
                        agg_out["dram_total_tbs"] = ((sum_dr or 0.0) + (sum_dw or 0.0)) / (sum_wall * 1e6)
                sum_act_max = agg_out.get("active_cycles_max_sm")
                if sum_act_max is not None and sum_act_max > 0 and (sum_dr is not None or sum_dw is not None):
                    agg_out["dram_bytes_per_clk"] = ((sum_dr or 0.0) + (sum_dw or 0.0)) / sum_act_max
                if "xbar_write_bytes" in agg_out:
                    for r in rows:
                        if "xbar_write_metric" in r:
                            agg_out["xbar_write_metric"] = r["xbar_write_metric"]
                            break
                    if active_sum is not None and active_sum > 0:
                        agg_out["xbar_write_bytes_per_clk_sm"] = agg_out["xbar_write_bytes"] / active_sum
                        if "xbar_read_bytes" in agg_out:
                            agg_out["xbar_total_bytes_per_clk_sm"] = (
                                agg_out["xbar_read_bytes"] + agg_out["xbar_write_bytes"]
                            ) / active_sum
                for nested in ("l2_miss_bytes", "l2_hit_bytes"):
                    sub_dicts = [r[nested] for r in rows if isinstance(r.get(nested), dict)]
                    if sub_dicts:
                        sub_keys = list(dict.fromkeys(sk for sd in sub_dicts for sk in sd.keys()))
                        agg_out[nested] = {
                            sk: float(sum(sd[sk] for sd in sub_dicts if sk in sd))
                            for sk in sub_keys
                        }
                man = self.manifest()
                raw_f = man.get("floors")
                mf_sum: dict[str, Any] = {}
                if isinstance(raw_f, dict):
                    mf_sum = raw_f
                elif isinstance(raw_f, list) and raw_f:
                    row_mfs = [r["manifest_floors"] for r in rows if isinstance(r.get("manifest_floors"), dict)]
                    if row_mfs:
                        mf_sum = dict(row_mfs[0])
                        for fk in (
                            "d_star_bytes", "d_star_dag_bytes", "dram_read_floor_bytes", "dram_floor_bytes", "d_star",
                            "l2_star_bytes", "l2_star_dag_bytes", "l2_read_floor_bytes", "l2_floor_bytes", "l2_star",
                            "xbar_star_bytes", "xbar_read_floor_bytes", "l1tex_read_floor_bytes",
                        ):
                            fvals = [float(rm[fk]) for rm in row_mfs if fk in rm and isinstance(rm[fk], (int, float)) and not isinstance(rm[fk], bool)]
                            if fvals:
                                mf_sum[fk] = float(sum(fvals))
                self._apply_manifest_floors(
                    agg_out, man, mf_sum,
                    agg_out.get("dram_read_bytes"), agg_out.get("xbar_read_bytes"), agg_out.get("l2_read_bytes"),
                )
                return agg_out

            agg_fn = np.mean if mode in ("avg", "mean") else np.median
            agg_out = {
                "agg": "avg" if mode in ("avg", "mean") else "median",
                "num_ranges": len(rows),
                "range_indices": [int(r["range_idx"]) for r in rows],
            }
            if kernels:
                agg_out["kernel"] = kernels[0] if len(set(kernels)) == 1 else kernels
            skip_keys = {"range_idx", "kernel", "manifest_floors", "l2_star_metric", "xbar_write_metric", "l2_miss_bytes", "l2_hit_bytes", "l2_warm_entry"}
            all_keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
            for k in all_keys:
                if k in skip_keys:
                    continue
                vals = [r[k] for r in rows if k in r and isinstance(r[k], (int, float)) and not isinstance(r[k], bool)]
                if vals:
                    agg_out[k] = float(agg_fn(vals))
                elif all(k in r and r[k] is None for r in rows):
                    agg_out[k] = None
            for nested in ("l2_miss_bytes", "l2_hit_bytes"):
                sub_dicts = [r[nested] for r in rows if isinstance(r.get(nested), dict)]
                if sub_dicts:
                    sub_keys = list(dict.fromkeys(sk for sd in sub_dicts for sk in sd.keys()))
                    agg_out[nested] = {
                        sk: float(agg_fn([sd[sk] for sd in sub_dicts if sk in sd]))
                        for sk in sub_keys
                    }
            for meta_k in ("l2_star_metric", "xbar_write_metric", "manifest_floors"):
                for r in rows:
                    if meta_k in r:
                        agg_out[meta_k] = r[meta_k]
                        break
            if isinstance(agg_out.get("d_star_bytes"), (int, float)) and agg_out["d_star_bytes"] > 0 and "dram_read_bytes" in agg_out:
                agg_out["l2_warm_entry"] = bool(agg_out["dram_read_bytes"] < 0.5 * agg_out["d_star_bytes"])
            return agg_out

        idx = launch if launch is not None else int(range_idx)  # type: ignore[arg-type]
        rids = self._available_range_ids()
        if not rids:
            raise FileNotFoundError(f"No samples or units data available in {self.dir}")
        if kernel is not None and kernel != "":
            matched = self._filter_range_ids_by_kernel(rids, kernel)
            if not matched:
                avail = sorted({k for k in self._range_kernel_map().values() if k})
                raise ValueError(
                    f"No ranges matching kernel={kernel!r} in {self.dir}; available kernels: {avail}"
                )
            if -len(matched) <= idx < len(matched):
                rid = matched[idx]
            else:
                raise IndexError(
                    f"Index {idx} out of range for {len(matched)} launch(es) matching kernel={kernel!r} "
                    f"in {self.dir}; matched range_idx={matched}"
                )
        elif idx < 0:
            rid = rids[idx]
        elif idx in rids:
            rid = idx
        else:
            raise IndexError(f"Range {idx} not found in {self.dir}; available: {rids}")

        u: UnitSeries | None = None
        try:
            u = self.units(range_idx=rid)
        except FileNotFoundError:
            u = None
        s: dict[str, np.ndarray] = {}
        try:
            s = self.samples(range_idx=rid)
        except FileNotFoundError:
            s = {}

        def _total(metric: str) -> float | None:
            if u is not None and metric in u:
                return float(np.asarray(u[metric].values, dtype=np.float64).sum())
            if metric in s and len(s[metric]):
                return float(np.asarray(s[metric], dtype=np.float64).sum())
            return None

        def _per_sm_vec(metric: str) -> np.ndarray | None:
            if u is not None and metric in u:
                return self.per_sm(metric, range_idx=rid).sum(axis=0)
            return None

        out: dict[str, Any] = {"range_idx": rid}
        lrec = next((r for r in self.launches() if r.get("kind") in ("range", "pm") and int(r.get("range", -1)) == rid), None)
        if lrec is not None:
            if lrec.get("kernel"):
                out["kernel"] = lrec["kernel"]
            if "wall_us" in lrec:
                out["wall_us"] = float(lrec["wall_us"])

        tc_metric = next(
            (m for m in ("sm__pipe_tensor_cycles_active.sum", "sm__pipe_tensor_cycles_active_realtime.sum")
             if (u is not None and m in u) or m in s),
            None,
        )
        tc_sm = _per_sm_vec(tc_metric) if tc_metric else None
        active_sm = _per_sm_vec("sm__cycles_active.sum")
        elapsed_sm = _per_sm_vec("sm__cycles_elapsed.sum")

        if tc_sm is not None:
            tc_sum: float | None = float(tc_sm.sum())
        elif tc_metric is not None:
            raw_tc = _total(tc_metric)
            div = 4.0 if tc_metric == "sm__pipe_tensor_cycles_active.sum" else 1.0
            tc_sum = (raw_tc / div) if raw_tc is not None else None
        else:
            tc_sum = None
        active_sum = float(active_sm.sum()) if active_sm is not None else _total("sm__cycles_active.sum")
        elapsed_sum = float(elapsed_sm.sum()) if elapsed_sm is not None else _total("sm__cycles_elapsed.sum")

        num_sms = (
            len(active_sm) if active_sm is not None
            else (len(elapsed_sm) if elapsed_sm is not None else (len(tc_sm) if tc_sm is not None else None))
        )
        if num_sms is not None:
            out["num_sms"] = int(num_sms)
        if active_sm is not None:
            out["active_sms"] = int(np.count_nonzero(active_sm > 0))
        if tc_sum is not None:
            out["tc_cycles_sm_sum"] = tc_sum
        if active_sum is not None:
            out["active_cycles_sm_sum"] = active_sum
        if elapsed_sum is not None:
            out["elapsed_cycles_sm_sum"] = elapsed_sum

        active_max_sm = float(active_sm.max()) if (active_sm is not None and len(active_sm)) else None
        elapsed_max_sm = float(elapsed_sm.max()) if (elapsed_sm is not None and len(elapsed_sm)) else None
        if active_max_sm is not None:
            out["active_cycles_max_sm"] = active_max_sm
        if elapsed_max_sm is not None:
            out["elapsed_cycles_max_sm"] = elapsed_max_sm

        if tc_sum is not None and active_sum is not None and active_sum > 0:
            out["cmfu_active"] = tc_sum / active_sum
        if tc_sum is not None and elapsed_sum is not None and elapsed_sum > 0:
            out["cmfu_elapsed"] = tc_sum / elapsed_sum
        if tc_sum is not None and num_sms:
            denom_max = active_max_sm if (active_max_sm and active_max_sm > 0) else elapsed_max_sm
            if denom_max and denom_max > 0:
                out["cmfu_slowest_sm"] = tc_sum / (float(num_sms) * denom_max)
        if tc_sum is not None and active_sm is not None and active_max_sm and active_max_sm > 0:
            act_n = int(np.count_nonzero(active_sm > 0))
            if act_n > 0:
                out["cmfu_slowest_active_sm"] = (tc_sum / float(act_n)) / active_max_sm
        if elapsed_max_sm is not None and active_max_sm is not None:
            out["cupti_boundary_idle_cycles"] = max(0.0, elapsed_max_sm - active_max_sm)
        if active_sm is not None and active_max_sm and active_max_sm > 0:
            nz = active_sm[active_sm > 0]
            out["skew"] = (1.0 - float(nz.mean()) / active_max_sm) if len(nz) else 0.0

        dram_rd = _total("dram__bytes_read.sum")
        dram_wr = _total("dram__bytes_write.sum")
        xbar_rd = _total("l1tex__m_xbar2l1tex_read_bytes.sum")
        xbar_wr_direct = _total("l1tex__m_l1tex2xbar_write_bytes.sum")
        xbar_wr_tma_st = _total("l1tex__m_l1tex2xbar_write_bytes_mem_global_op_tma_st.sum")
        xbar_wr_tma_red = _total("l1tex__m_l1tex2xbar_write_bytes_mem_global_op_tma_red.sum")
        l2_rd_sec = _total("lts__t_sectors_srcunit_tex_op_read.sum")
        l2_wr_sec = _total("lts__t_sectors_srcunit_tex_op_write.sum")
        l2_red_sec = _total("lts__t_sectors_srcunit_tex_op_red.sum")
        l2_rd = l2_rd_sec * 32.0 if l2_rd_sec is not None else None
        l2_wr = l2_wr_sec * 32.0 if l2_wr_sec is not None else None
        l2_red = l2_red_sec * 32.0 if l2_red_sec is not None else None

        xbar_wr: float | None = None
        xbar_wr_metric: str | None = None
        if xbar_wr_direct is not None:
            xbar_wr = xbar_wr_direct
            xbar_wr_metric = "l1tex__m_l1tex2xbar_write_bytes.sum"
        elif xbar_wr_tma_st is not None or xbar_wr_tma_red is not None:
            xbar_wr = (xbar_wr_tma_st or 0.0) + (xbar_wr_tma_red or 0.0)
            xbar_wr_metric = (
                "l1tex__m_l1tex2xbar_write_bytes_mem_global_op_tma_st+red.sum"
                if (xbar_wr_tma_st is not None and xbar_wr_tma_red is not None)
                else ("l1tex__m_l1tex2xbar_write_bytes_mem_global_op_tma_st.sum"
                      if xbar_wr_tma_st is not None
                      else "l1tex__m_l1tex2xbar_write_bytes_mem_global_op_tma_red.sum")
            )
        elif l2_wr is not None or l2_red is not None:
            # On GB100, l1tex__m_l1tex2xbar_write_bytes.sum requires P=2 (P=3 with xbar2l1tex_read),
            # whereas lts__t_sectors_srcunit_tex_op_{write,red}.sum are P=1 and byte-exact (1.000x, zero fanout/double-count).
            xbar_wr = (l2_wr or 0.0) + (l2_red or 0.0)
            xbar_wr_metric = (
                "lts__t_sectors_srcunit_tex_op_write+red.sum"
                if (l2_wr is not None and l2_red is not None)
                else ("lts__t_sectors_srcunit_tex_op_write.sum"
                      if l2_wr is not None
                      else "lts__t_sectors_srcunit_tex_op_red.sum")
            )

        if dram_rd is not None:
            out["dram_read_bytes"] = dram_rd
        if dram_wr is not None:
            out["dram_write_bytes"] = dram_wr
        dur_us: float | None = out.get("wall_us") if (isinstance(out.get("wall_us"), (int, float)) and out["wall_us"] > 0) else None
        if dur_us is None and u is not None and len(u.t_start_ns) and len(u.t_end_ns):
            dt_ns = int(u.t_end_ns[-1]) - int(u.t_start_ns[0])
            if dt_ns > 0:
                dur_us = dt_ns / 1e3
        if dur_us is None and "t_start_ns" in s and "t_end_ns" in s and len(s["t_start_ns"]):
            dt_ns = int(s["t_end_ns"][-1]) - int(s["t_start_ns"][0])
            if dt_ns > 0:
                dur_us = dt_ns / 1e3
        if dur_us is not None and dur_us > 0:
            if dram_rd is not None:
                out["dram_read_tbs"] = dram_rd / (dur_us * 1e6)
            if dram_wr is not None:
                out["dram_write_tbs"] = dram_wr / (dur_us * 1e6)
            if dram_rd is not None or dram_wr is not None:
                out["dram_total_tbs"] = ((dram_rd or 0.0) + (dram_wr or 0.0)) / (dur_us * 1e6)
        if active_max_sm is not None and active_max_sm > 0 and (dram_rd is not None or dram_wr is not None):
            out["dram_bytes_per_clk"] = ((dram_rd or 0.0) + (dram_wr or 0.0)) / active_max_sm
        if xbar_rd is not None:
            out["xbar_read_bytes"] = xbar_rd
            if active_sum is not None and active_sum > 0:
                out["xbar_bytes_per_clk_sm"] = xbar_rd / active_sum
        if xbar_wr is not None:
            out["xbar_write_bytes"] = xbar_wr
            if xbar_wr_metric is not None:
                out["xbar_write_metric"] = xbar_wr_metric
            if active_sum is not None and active_sum > 0:
                out["xbar_write_bytes_per_clk_sm"] = xbar_wr / active_sum
                if xbar_rd is not None:
                    out["xbar_total_bytes_per_clk_sm"] = (xbar_rd + xbar_wr) / active_sum
        if l2_rd is not None:
            out["l2_read_bytes"] = l2_rd
        if l2_wr is not None:
            out["l2_write_bytes"] = l2_wr
        if l2_red is not None:
            out["l2_red_bytes"] = l2_red

        miss_map = (
            ("evict_last", "lts__t_sectors_srcunit_tex_op_read_evict_last_lookup_miss.sum"),
            ("evict_normal", "lts__t_sectors_srcunit_tex_op_read_evict_normal_lookup_miss.sum"),
            ("evict_normal_demote", "lts__t_sectors_srcunit_tex_op_read_evict_normal_demote_lookup_miss.sum"),
            ("evict_first", "lts__t_sectors_srcunit_tex_op_read_evict_first_lookup_miss.sum"),
            ("tex_op_read_total", "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"),
            ("tex_total", "lts__t_sectors_srcunit_tex_lookup_miss.sum"),
            ("total", "lts__t_sectors_lookup_miss.sum"),
            ("dram_fill_device", "lts__d_sectors_fill_device.sum"),
        )
        miss_bytes = {k: v * 32.0 for k, m in miss_map if (v := _total(m)) is not None}
        if "tex_op_read_total" in miss_bytes and "dram_fill_device" in miss_bytes:
            miss_bytes["nvhbi_peer_fill_est_bytes"] = max(0.0, miss_bytes["tex_op_read_total"] - miss_bytes["dram_fill_device"])
        if miss_bytes:
            out["l2_miss_bytes"] = miss_bytes

        hit_map = (
            ("evict_last", "lts__t_sectors_srcunit_tex_op_read_evict_last_lookup_hit.sum"),
            ("evict_normal", "lts__t_sectors_srcunit_tex_op_read_evict_normal_lookup_hit.sum"),
            ("evict_normal_demote", "lts__t_sectors_srcunit_tex_op_read_evict_normal_demote_lookup_hit.sum"),
            ("evict_first", "lts__t_sectors_srcunit_tex_op_read_evict_first_lookup_hit.sum"),
            ("tex_op_read_total", "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"),
            ("total", "lts__t_sectors_lookup_hit.sum"),
        )
        hit_bytes = {k: v * 32.0 for k, m in hit_map if (v := _total(m)) is not None}
        if hit_bytes:
            out["l2_hit_bytes"] = hit_bytes

        man = self.manifest()
        raw_f = man.get("floors")
        mf: dict[str, Any] = {}
        if isinstance(raw_f, dict):
            mf = raw_f
        elif isinstance(raw_f, list) and raw_f:
            matched_mf = next((r for r in raw_f if isinstance(r, dict) and r.get("range_idx") == rid), None)
            if matched_mf is None and out.get("kernel"):
                matched_mf = next((r for r in raw_f if isinstance(r, dict) and r.get("kernel") == out["kernel"]), None)
            if matched_mf is not None:
                mf = matched_mf
            else:
                cand = raw_f[idx] if (-len(raw_f) <= idx < len(raw_f)) else raw_f[0]
                if isinstance(cand, dict):
                    mf = cand

        self._apply_manifest_floors(out, man, mf, dram_rd, xbar_rd, l2_rd)

        return out

    def op_marks(self) -> list[dict[str, int]]:
        """Load device-side ArgusOpMark records from op_marks.bin (32 B struct), op_marks.csv, or manifest['op_marks']."""
        rows: list[dict[str, int]] = []
        for cand in (self.dir / "op_marks.bin", self.dir / f"{self.tag}_op_marks.bin"):
            if cand.exists():
                buf = cand.read_bytes()
                n = len(buf) // 32
                for i in range(n):
                    sm_id, op_id, t_ns, pm0, pm1, pm2, pm3 = struct.unpack_from("<IIQIIII", buf, i * 32)
                    rows.append({"sm_id": sm_id, "op_id": op_id, "t_ns": t_ns, "pm0": pm0, "pm1": pm1, "pm2": pm2, "pm3": pm3})
                return rows
        for cand in (self.dir / "op_marks.csv", self.dir / f"{self.tag}_op_marks.csv"):
            if cand.exists():
                with cand.open(newline="") as f:
                    for r in csv.DictReader(f):
                        rows.append({
                            "sm_id": int(r.get("sm_id", 0)), "op_id": int(r.get("op_id", 0)),
                            "t_ns": int(r.get("t_ns", 0)), "pm0": int(r.get("pm0", 0)),
                            "pm1": int(r.get("pm1", 0)), "pm2": int(r.get("pm2", 0)), "pm3": int(r.get("pm3", 0)),
                        })
                return rows
        for m in self.manifest().get("op_marks", []):
            rows.append({
                "sm_id": int(m.get("sm_id", 0)), "op_id": int(m.get("op_id", 0)),
                "t_ns": int(m.get("t_ns", 0)), "pm0": int(m.get("pm0", 0)),
                "pm1": int(m.get("pm1", 0)), "pm2": int(m.get("pm2", 0)), "pm3": int(m.get("pm3", 0)),
            })
        return rows

    def meta(self) -> dict[str, Any]:
        u = self.units()
        s = self.samples()
        mstat = self._metrics_status()
        pma_p = self.dir / f"{self.tag}_pma.bin"
        raw_pkts = int(pma_p.stat().st_size // 32) if pma_p.exists() else 0
        if self._pc_cache is not None:
            pc_n = int(len(self._pc_cache[0]))
        else:
            if self._pc_agg_cache is None and pma_p.exists():
                self.pc_agg()
            pc_n = int(self._pc_agg_cache[3]) if self._pc_agg_cache else 0
        sass_n = (
            len(self._sass_cache)
            if self._sass_cache is not None
            else (len(self.sass()) if (self.dir / "sass.txt").exists() else 0)
        )
        return {
            "dir": str(self.dir),
            "tag": self.tag,
            "capture": self._meta,
            "launches": self.launches(),
            "raw_pma_packets": raw_pkts,
            "pc_samples": pc_n,
            "topology": {k: v for k, v in self.topology().items() if not k.startswith(("unit_to_", "_"))},
            "sample_rows": int(len(next(iter(s.values()), []))) if s else 0,
            "sample_metrics": [k for k in s.keys() if k not in ("idx", "range", "t_start_ns", "t_end_ns")],
            "requested_metrics": list(mstat.get("requested_metrics", [])),
            "scheduled_metrics": list(mstat.get("scheduled_metrics", [])),
            "dropped_metrics": list(mstat.get("dropped_metrics", [])),
            "unit_counters": [
                {"metric": c.metric, "num_units": c.num_units, "max_recs": c.max_recs,
                 "segments": int(c.raw_values.shape[0]),
                 "scale": c.scale if math.isfinite(c.scale) else 1.0,
                 "unit_domain": c.unit_domain, "per_sm_divisor": c.per_sm_divisor, "exact": c.exact}
                for c in (u.counters if u else [])
            ],
            "sass_instructions": sass_n,
            "op_marks": len(self.op_marks()),
            "has_manifest": (self.dir / "manifest.json").exists(),
        }

    def info(self) -> dict[str, Any]:
        """Alias for `meta()`, symmetric with the `argus info <dir>` CLI command."""
        return self.meta()

    def _pc_func_names(self) -> list[str]:
        if self._pc_cache is not None:
            return list(self._pc_cache[1].get("_func_names") or [])
        if self._pc_agg_cache is not None:
            return list(self._pc_agg_cache[1].get("_func_names") or [])
        return []

    def _pc_off_to_fn(self) -> tuple[dict[int, str], str]:
        off_to_fn: dict[int, str] = {}
        # Prefer dominant (most-sampled) kernel as default fallback, never blindly launches[0]
        k_samples: dict[str, int] = {}
        for r in self.launches():
            if r.get("kind") == "pc" and r.get("kernel"):
                kn = str(r["kernel"])
                k_samples[kn] = k_samples.get(kn, 0) + int(r.get("samples", 0) or 0)
        def_fn = max(k_samples.keys(), key=lambda k: k_samples[k]) if k_samples else ""
        for cf in _sorted_range_files(list(self.dir.glob(f"{self.tag}_pc_r*.csv"))):
            with cf.open(newline="") as f:
                for row in csv.DictReader(f):
                    fn = row.get("func", "")
                    if fn and fn != "?":
                        off = int(row["pc_offset"])
                        if off not in off_to_fn or (def_fn and fn == def_fn):
                            off_to_fn[off] = fn
        if not def_fn:
            uniq = set(off_to_fn.values())
            if len(uniq) == 1:
                def_fn = next(iter(uniq))
        return off_to_fn, def_fn

    def _pc_funcs_for_rows(self, arr: np.ndarray, off_list: list[int]) -> Any:
        """Resolve exact per-row `func` names using per-range `func_id` when available, else CSV fallback."""
        fnames = self._pc_func_names()
        if fnames and "func_id" in arr.dtype.names:
            fids = arr["func_id"]
            if len(fids) == 0:
                return []
            if bool(np.all(fids >= 0)):
                if len(fnames) == 1:
                    return itertools.repeat(fnames[0])
                return [fnames[int(fid)] for fid in fids.tolist()]
            off_to_fn, def_fn = self._pc_off_to_fn()
            return [
                fnames[int(fid)] if fid >= 0 else off_to_fn.get(o, def_fn)
                for fid, o in zip(fids.tolist(), off_list)
            ]
        off_to_fn, def_fn = self._pc_off_to_fn()
        uniq_fns = set(off_to_fn.values()) | ({def_fn} if def_fn else set())
        if not off_to_fn or (len(uniq_fns) == 1):
            return itertools.repeat(next(iter(uniq_fns), def_fn))
        return [off_to_fn.get(o, def_fn) for o in off_list]

    def _raw_roles(self) -> list[dict[str, Any]]:
        if self._roles_override is not None:
            return self._roles_override
        rp = self.dir / "pc_roles.json"
        if rp.exists():
            try:
                return self._normalize_roles(rp)
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                pass
        raw = self.manifest().get("roles")
        if raw:
            try:
                return self._normalize_roles(raw)
            except (ValueError, TypeError):
                return raw if isinstance(raw, list) else []
        return []

    def _role_ranges(self) -> tuple[list[tuple[str, int, int, str, bool]], list[tuple[str, int, int, str]]]:
        """Parse `set_pc_roles(...)` / `manifest['roles']` into (pc_ranges, warp_ranges)."""
        raw = self._raw_roles()
        if not raw:
            return [], []
        pc_parsed: list[tuple[str, int, int, str]] = []
        warp_parsed: list[tuple[str, int, int, str]] = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            nm = str(r.get("name", ""))
            fn = str(r.get("func", ""))
            if "warp_start" in r and "warp_end" in r and r["warp_start"] is not None and r["warp_end"] is not None:
                ws = int(r["warp_start"], 0) if isinstance(r["warp_start"], str) else int(r["warp_start"])
                we = int(r["warp_end"], 0) if isinstance(r["warp_end"], str) else int(r["warp_end"])
                warp_parsed.append((nm, ws, we, fn))
            elif "pc_start" in r and "pc_end" in r and r["pc_start"] is not None and r["pc_end"] is not None:
                ps = int(r["pc_start"], 0) if isinstance(r["pc_start"], str) else int(r["pc_start"])
                pe = int(r["pc_end"], 0) if isinstance(r["pc_end"], str) else int(r["pc_end"])
                pc_parsed.append((nm, ps, pe, fn))
        starts_by_fn: dict[str, set[int]] = {}
        for _, ps, _, fn in pc_parsed:
            starts_by_fn.setdefault(fn, set()).add(ps)
        pc_ranges = [(nm, ps, pe, fn, pe not in starts_by_fn.get(fn, set())) for nm, ps, pe, fn in pc_parsed]
        return pc_ranges, warp_parsed

    def _map_roles(self, offsets: list[int], funcs: Any, warps: list[int] | None = None) -> Any:
        pc_ranges, warp_ranges = self._role_ranges()
        if not pc_ranges and not warp_ranges:
            return itertools.repeat("")
        if warp_ranges and not pc_ranges and warps is not None:
            wcache: dict[tuple[int, str], str] = {}
            out: list[str] = []
            for wp, fn in zip(warps, funcs):
                key = (wp, fn)
                hit = wcache.get(key)
                if hit is None:
                    hit = ""
                    for nm, ws, we, rfn in warp_ranges:
                        if rfn and rfn not in fn:
                            continue
                        if ws <= wp <= we:
                            hit = nm
                            break
                    wcache[key] = hit
                out.append(hit)
            return out
        if pc_ranges and not warp_ranges:
            cache: dict[tuple[int, str], str] = {}
            out = []
            for off, fn in zip(offsets, funcs):
                key = (off, fn)
                hit = cache.get(key)
                if hit is None:
                    hit = ""
                    for nm, ps, pe, rfn, incl in pc_ranges:
                        if rfn and rfn not in fn:
                            continue
                        if (ps <= off <= pe) if incl else (ps <= off < pe):
                            hit = nm
                            break
                    cache[key] = hit
                out.append(hit)
            return out
        mcache: dict[tuple[int, int, str], str] = {}
        out = []
        w_iter = warps if warps is not None else itertools.repeat(-1)
        for off, wp, fn in zip(offsets, w_iter, funcs):
            key3 = (off, wp, fn)
            hit = mcache.get(key3)
            if hit is None:
                hit = ""
                for nm, ps, pe, rfn, incl in pc_ranges:
                    if rfn and rfn not in fn:
                        continue
                    if (ps <= off <= pe) if incl else (ps <= off < pe):
                        hit = nm
                        break
                if not hit and wp >= 0:
                    for nm, ws, we, rfn in warp_ranges:
                        if rfn and rfn not in fn:
                            continue
                        if ws <= wp <= we:
                            hit = nm
                            break
                mcache[key3] = hit
            out.append(hit)
        return out

    def _is_dual_die(self, u: UnitSeries | None) -> bool:
        if self.topology().get("dies", 1) == 2:
            return True
        if u:
            for c in u.counters:
                if c.max_recs in (160, 192, 640) or c.num_units in (148, 184, 592):
                    return True
        return False

    @staticmethod
    def _unit_dies(c: Any, ui: np.ndarray, slots: np.ndarray, dual_die: bool) -> np.ndarray:
        if not dual_die or len(ui) == 0:
            return np.zeros(len(ui), dtype=np.int8)
        m = c.metric.lower()
        if "lts__" in m or c.num_units == 184 or c.max_recs == 192:
            return (ui >= (c.num_units // 2)).astype(np.int8)
        if "dram__" in m or "fbpa__" in m or c.num_units == 64:
            return (ui >= (c.num_units // 2)).astype(np.int8)
        if c.max_recs in (80, 160, 640):
            return (slots >= (c.max_recs // 2)).astype(np.int8)
        return np.zeros(len(ui), dtype=np.int8)

    def _load_table(self, con: sqlite3.Connection, name: str) -> None:
        if name in self._loaded_tables:
            return
        self._loaded_tables.add(name)

        if name == "launches":
            con.execute("CREATE TABLE IF NOT EXISTS launches(kind TEXT, range_idx INT, kernel TEXT, samples INT, wall_us REAL)")
            self._schema_tables.add("launches")
            con.executemany(
                "INSERT INTO launches VALUES (?,?,?,?,?)",
                [(r.get("kind",""), r.get("range",0), r.get("kernel",""), r.get("samples",0), r.get("wall_us",0.0)) for r in self.launches()],
            )
        elif name == "pc":
            pc = self.pc()
            km = self.stall_keymap()
            con.execute(
                "CREATE TABLE IF NOT EXISTS pc(sm_id INT, slot INT, die INT, unit INT, gpc INT, tpc INT, seq INT, pkt_idx INT, "
                "pc INT, pc_offset INT, warp INT, smsp INT, stall_key INT, stall TEXT, not_issued INT, func TEXT, role TEXT)"
            )
            self._schema_tables.add("pc")
            if len(pc):
                sk_list = pc["stall_key"].tolist()
                off_list = pc["pc_offset"].tolist()
                warp_list = pc["warp"].tolist()
                stalls = [km.get(k, f"k{k}") for k in sk_list]
                funcs = self._pc_funcs_for_rows(pc, off_list)
                if isinstance(funcs, itertools.repeat):
                    single_fn = next(iter(funcs))
                    funcs = itertools.repeat(single_fn)
                    fn_for_roles: Any = itertools.repeat(single_fn)
                else:
                    fn_for_roles = funcs
                roles = self._map_roles(off_list, fn_for_roles, warps=warp_list)
                with con:
                    con.executemany(
                        "INSERT INTO pc VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        zip(
                            pc["sm_id"].tolist(), pc["slot"].tolist(), pc["die"].tolist(), pc["unit"].tolist(),
                            pc["gpc"].tolist(), pc["tpc"].tolist(), pc["seq"].tolist(), pc["pkt_idx"].tolist(),
                            pc["pc"].tolist(), off_list, warp_list, pc["smsp"].tolist(),
                            sk_list, stalls, pc["not_issued"].tolist(), funcs, roles,
                        ),
                    )
            con.execute("CREATE INDEX IF NOT EXISTS idx_pc_func_off ON pc(func, pc_offset)")
        elif name == "pc_agg":
            u_pc = self.pc_agg()
            km = self.stall_keymap()
            con.execute(
                "CREATE TABLE IF NOT EXISTS pc_agg(sm_id INT, slot INT, die INT, warp INT, func TEXT, "
                "pc_offset INT, stall_key INT, stall TEXT, not_issued INT, samples INT, role TEXT)"
            )
            self._schema_tables.add("pc_agg")
            if len(u_pc):
                u_sk = u_pc["stall_key"].tolist()
                u_off = u_pc["pc_offset"].tolist()
                u_warp = u_pc["warp"].tolist()
                u_stalls = [km.get(k, f"k{k}") for k in u_sk]
                u_funcs = self._pc_funcs_for_rows(u_pc, u_off)
                if isinstance(u_funcs, itertools.repeat):
                    single_fn = next(iter(u_funcs))
                    u_funcs = itertools.repeat(single_fn)
                    u_fn_for_roles: Any = itertools.repeat(single_fn)
                else:
                    u_fn_for_roles = u_funcs
                u_roles = self._map_roles(u_off, u_fn_for_roles, warps=u_warp)
                with con:
                    con.executemany(
                        "INSERT INTO pc_agg VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        zip(
                            u_pc["sm_id"].tolist(), u_pc["slot"].tolist(), u_pc["die"].tolist(),
                            u_warp, u_funcs, u_off, u_sk, u_stalls,
                            u_pc["not_issued"].tolist(), u_pc["samples"].tolist(), u_roles,
                        ),
                    )
            con.execute("CREATE INDEX IF NOT EXISTS idx_pc_agg_func_off ON pc_agg(func, pc_offset)")
        elif name == "samples":
            s = self.samples()
            if s:
                cols = list(s.keys())
                safe = [re.sub(r"[^A-Za-z0-9_]", "_", c) for c in cols]
                col_ddl = ", ".join(f'"{sc}" {"INT" if c in ("idx","range","t_start_ns","t_end_ns") else "REAL"}' for c, sc in zip(cols, safe))
                con.execute(f"CREATE TABLE IF NOT EXISTS samples({col_ddl})")
                self._schema_tables.add("samples")
                ph = ",".join("?" * len(cols))
                col_lists = [s[c].tolist() for c in cols]
                con.executemany(f"INSERT INTO samples VALUES ({ph})", zip(*col_lists))
        elif name == "units_meta":
            u = self.units()
            dies = 2 if self._is_dual_die(u) else 1
            con.execute(
                "CREATE TABLE IF NOT EXISTS units_meta(counter_idx INT, metric TEXT, num_units INT, max_recs INT, "
                "scale REAL, exact INT, dies INT, unit_domain TEXT, per_sm_divisor REAL)"
            )
            self._schema_tables.add("units_meta")
            if u:
                con.executemany(
                    "INSERT INTO units_meta VALUES (?,?,?,?,?,?,?,?,?)",
                    [(ci, c.metric, c.num_units, c.max_recs, c.scale, int(c.exact), dies, c.unit_domain, c.per_sm_divisor)
                     for ci, c in enumerate(u.counters)],
                )
        elif name == "units":
            u = self.units()
            dual_die = self._is_dual_die(u)
            con.execute("CREATE TABLE IF NOT EXISTS units(seg INT, range_idx INT, t_start_ns INT, t_end_ns INT, counter_idx INT, metric TEXT, unit_idx INT, slot INT, die INT, raw_val INT, val REAL)")
            self._schema_tables.add("units")
            if u:
                r_arr = u.range_idx if u.range_idx is not None else np.zeros(len(u.t_start_ns), dtype=np.int64)
                for ci, c in enumerate(u.counters):
                    T, U = c.raw_values.shape
                    if T == 0 or U == 0:
                        continue
                    if T <= 8:
                        si, ui = np.meshgrid(np.arange(T, dtype=np.int64), np.arange(U, dtype=np.int64), indexing="ij")
                        si, ui = si.ravel(), ui.ravel()
                    else:
                        si, ui = np.nonzero(c.raw_values)
                    if len(si) == 0:
                        continue
                    ri = r_arr[si].tolist()
                    ts = u.t_start_ns[si].tolist()
                    te = u.t_end_ns[si].tolist()
                    slots = c.valid_slots[ui]
                    dies = self._unit_dies(c, ui, slots, dual_die)
                    rv = c.raw_values[si, ui]
                    s_fac = c.scale if np.isfinite(c.scale) else 1.0
                    val = (rv.astype(np.float64) * s_fac).tolist()
                    con.executemany(
                        "INSERT INTO units VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        zip(
                            si.tolist(), ri, ts, te, itertools.repeat(ci), itertools.repeat(c.metric),
                            ui.tolist(), slots.tolist(), dies.tolist(), rv.tolist(), val,
                        ),
                    )
        elif name == "sass":
            con.execute(
                "CREATE TABLE IF NOT EXISTS sass(func TEXT, pc_offset INT, op TEXT, text TEXT, hex TEXT, "
                "ctl_hex TEXT, ctl_stall INT, ctl_yield INT, ctl_wb INT, ctl_rb INT, ctl_wait_mask INT)"
            )
            self._schema_tables.add("sass")
            con.executemany(
                "INSERT INTO sass VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(r["func"], r["pc_offset"], r["op"], r["text"], r["hex"],
                  r.get("ctl_hex", ""), r.get("ctl_stall"), r.get("ctl_yield"),
                  r.get("ctl_wb"), r.get("ctl_rb"), r.get("ctl_wait_mask")) for r in self.sass()],
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_sass_func_off ON sass(func, pc_offset)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_sass_off ON sass(pc_offset)")
        elif name in ("pc_sass", "pc_sass_by_role"):
            self._load_table(con, "pc_agg")
            self._load_table(con, "sass")
            con.execute(f"DROP TABLE IF EXISTS {name}")
            con.execute(self._FIXED_TABLE_DDL[name])
            with con:
                con.execute(self._MATERIALIZED_PC_SASS_SQL[name])
            if name == "pc_sass":
                con.execute("CREATE INDEX IF NOT EXISTS idx_pc_sass_func_off ON pc_sass(func, pc_offset)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_pc_sass_role ON pc_sass(role, samples DESC)")
            else:
                con.execute("CREATE INDEX IF NOT EXISTS idx_pc_sass_by_role_fr ON pc_sass_by_role(func, role, samples DESC)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_pc_sass_by_role_off ON pc_sass_by_role(func, role, pc_offset)")
            self._schema_tables.add(name)
        elif name == "op_marks":
            con.execute("CREATE TABLE IF NOT EXISTS op_marks(sm_id INT, op_id INT, t_ns INT, pm0 INT, pm1 INT, pm2 INT, pm3 INT)")
            self._schema_tables.add("op_marks")
            marks = self.op_marks()
            if marks:
                con.executemany(
                    "INSERT INTO op_marks VALUES (?,?,?,?,?,?,?)",
                    [(m["sm_id"], m["op_id"], m["t_ns"], m["pm0"], m["pm1"], m["pm2"], m["pm3"]) for m in marks],
                )
        elif name == "ops":
            man = self.manifest()
            if "ops" in man:
                self._create_dynamic_table(
                    con, "ops", man["ops"],
                    base_cols=[("id", "TEXT"), ("name", "TEXT"), ("kind", "TEXT"),
                               ("t_start_ns", "INT"), ("t_end_ns", "INT"), ("pc_start", "INT"), ("pc_end", "INT")],
                    default_id=True,
                )
        elif name == "tensors":
            man = self.manifest()
            if "tensors" in man:
                self._create_dynamic_table(
                    con, "tensors", man["tensors"],
                    base_cols=[("name", "TEXT"), ("addr", "INT"), ("size_bytes", "INT"), ("role", "TEXT")],
                    hex_int_cols={"addr"},
                )
        elif name == "floors":
            man = self.manifest()
            if "floors" in man:
                raw_f = man["floors"]
                f_rows = [raw_f] if isinstance(raw_f, dict) else (list(raw_f) if isinstance(raw_f, list) else [])
                self._create_dynamic_table(con, "floors", f_rows, base_cols=[])
        elif name == "roles":
            raw_roles = self._raw_roles()
            if raw_roles:
                self._create_dynamic_table(
                    con, "roles", raw_roles,
                    base_cols=[("name", "TEXT"), ("pc_start", "INT"), ("pc_end", "INT"), ("func", "TEXT")],
                    hex_int_cols={"pc_start", "pc_end"},
                )

    @staticmethod
    def _infer_dynamic_cols(rows: list[dict[str, Any]], base_cols: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Infer SQLite (col_name, col_type) list preserving `base_cols` plus extra scalar columns in `rows`."""
        cols: list[tuple[str, str]] = list(base_cols)
        seen = {c for c, _ in cols}
        extra_types: dict[str, str] = {}
        extra_order: list[str] = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            for k, v in r.items():
                if k in seen or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(k)):
                    continue
                if isinstance(v, (dict, list)):
                    continue
                if k not in extra_types:
                    extra_order.append(k)
                    extra_types[k] = "INT" if isinstance(v, (bool, int)) else ("REAL" if isinstance(v, float) else "TEXT")
                elif v is not None:
                    cur = extra_types[k]
                    if isinstance(v, float) and cur == "INT":
                        extra_types[k] = "REAL"
                    elif isinstance(v, str) and cur in ("INT", "REAL"):
                        extra_types[k] = "TEXT"
        for k in extra_order:
            cols.append((k, extra_types[k]))
        return cols

    @staticmethod
    def _create_dynamic_table(con: sqlite3.Connection, table: str, rows: list[dict[str, Any]],
                              base_cols: list[tuple[str, str]], *, default_id: bool = False,
                              hex_int_cols: set[str] | None = None) -> None:
        """Create a SQLite table preserving `base_cols` PLUS all extra scalar columns found in `rows`."""
        cols = Run._infer_dynamic_cols(rows, base_cols)
        if not cols:
            return
        ddl = ", ".join(f'"{c}" {t}' for c, t in cols)
        con.execute(f"CREATE TABLE IF NOT EXISTS {table}({ddl})")
        ph = ",".join("?" * len(cols))
        hcols = hex_int_cols or set()
        out_rows = []
        for idx, r in enumerate(rows):
            if not isinstance(r, dict):
                continue
            vals = []
            for c, t in cols:
                v = r.get(c)
                if v is None:
                    if default_id and c == "id":
                        v = str(idx)
                    elif c in ("name", "kind", "role") and t == "TEXT":
                        v = ""
                    elif c in ("addr", "size_bytes") and t == "INT":
                        v = 0
                elif c in hcols and isinstance(v, str):
                    v = int(v, 0)
                elif t == "INT" and isinstance(v, bool):
                    v = int(v)
                elif t == "TEXT" and not isinstance(v, str):
                    v = str(v)
                vals.append(v)
            out_rows.append(tuple(vals))
        if out_rows:
            con.executemany(f"INSERT INTO {table} VALUES ({ph})", out_rows)

    _FIXED_TABLE_SCHEMAS: dict[str, list[str]] = {
        "launches": ["kind", "range_idx", "kernel", "samples", "wall_us"],
        "pc": ["sm_id", "slot", "die", "unit", "gpc", "tpc", "seq", "pkt_idx",
               "pc", "pc_offset", "warp", "smsp", "stall_key", "stall", "not_issued", "func", "role"],
        "pc_agg": ["sm_id", "slot", "die", "warp", "func", "pc_offset", "stall_key", "stall", "not_issued", "samples", "role"],
        "units_meta": ["counter_idx", "metric", "num_units", "max_recs", "scale", "exact", "dies", "unit_domain", "per_sm_divisor"],
        "units": ["seg", "range_idx", "t_start_ns", "t_end_ns", "counter_idx", "metric", "unit_idx", "slot", "die", "raw_val", "val"],
        "sass": ["func", "pc_offset", "op", "text", "hex", "ctl_hex", "ctl_stall", "ctl_yield", "ctl_wb", "ctl_rb", "ctl_wait_mask"],
        "pc_sass": [
            "func", "pc_offset", "pc_hex", "role", "stall", "samples", "pct_of_func",
            "inst", "ctl_stall", "ctl_yield", "ctl_wb", "ctl_rb", "ctl_wait_mask", "op",
        ],
        "pc_sass_by_role": [
            "func", "role", "pc_offset", "pc_hex", "stall", "samples", "pct_of_role", "pct_of_func",
            "inst", "ctl_stall", "ctl_yield", "ctl_wb", "ctl_rb", "ctl_wait_mask", "op",
        ],
        "op_marks": ["sm_id", "op_id", "t_ns", "pm0", "pm1", "pm2", "pm3"],
    }

    def schema(self) -> dict[str, list[str]]:
        """Return `{table_name: [column_names...]}` for all SQLite tables queryable via `run.sql(...)`.

        Introspects CSV headers and `manifest.json` without eagerly materializing large raw `pc`/`units` tables.
        """
        out: dict[str, list[str]] = {
            "launches": list(self._FIXED_TABLE_SCHEMAS["launches"]),
            "pc": list(self._FIXED_TABLE_SCHEMAS["pc"]),
            "pc_agg": list(self._FIXED_TABLE_SCHEMAS["pc_agg"]),
        }
        sfiles: list[Path] = []
        for pat in (f"{self.tag}_pm_r*.csv", f"{self.tag}_range_r*.csv"):
            sfiles.extend(self.dir.glob(pat))
        sfiles = _sorted_range_files(sfiles)
        if sfiles:
            raw_cols: list[str] = []
            for sf in sfiles:
                with sf.open(newline="") as f:
                    hdr = next(csv.reader(f), [])
                for c in hdr:
                    if c not in raw_cols:
                        raw_cols.append(c)
            if raw_cols:
                if len(sfiles) == 1:
                    ordered = list(raw_cols) + (["range"] if "range" not in raw_cols else [])
                else:
                    ordered = ["idx", "range"] + [c for c in raw_cols if c not in ("idx", "range")]
                out["samples"] = [re.sub(r"[^A-Za-z0-9_]", "_", c) for c in ordered]
        for t in ("units_meta", "units", "sass", "pc_sass", "pc_sass_by_role", "op_marks"):
            out[t] = list(self._FIXED_TABLE_SCHEMAS[t])
        man = self.manifest()
        if isinstance(man, dict):
            if "ops" in man and isinstance(man["ops"], list):
                cols = self._infer_dynamic_cols(
                    man["ops"],
                    [("id", "TEXT"), ("name", "TEXT"), ("kind", "TEXT"),
                     ("t_start_ns", "INT"), ("t_end_ns", "INT"), ("pc_start", "INT"), ("pc_end", "INT")],
                )
                if cols:
                    out["ops"] = [c for c, _ in cols]
            if "tensors" in man and isinstance(man["tensors"], list):
                cols = self._infer_dynamic_cols(
                    man["tensors"],
                    [("name", "TEXT"), ("addr", "INT"), ("size_bytes", "INT"), ("role", "TEXT")],
                )
                if cols:
                    out["tensors"] = [c for c, _ in cols]
            if "floors" in man:
                raw_f = man["floors"]
                f_rows = [raw_f] if isinstance(raw_f, dict) else (list(raw_f) if isinstance(raw_f, list) else [])
                cols = self._infer_dynamic_cols(f_rows, [])
                if cols:
                    out["floors"] = [c for c, _ in cols]
        raw_roles = self._raw_roles()
        if raw_roles:
            cols = self._infer_dynamic_cols(
                raw_roles,
                [("name", "TEXT"), ("pc_start", "INT"), ("pc_end", "INT"), ("func", "TEXT")],
            )
            if cols:
                out["roles"] = [c for c, _ in cols]
        return out

    _ALL_TABLES = ("launches", "pc", "pc_agg", "samples", "units_meta", "units", "sass", "pc_sass", "pc_sass_by_role", "op_marks", "ops", "tensors", "floors", "roles")

    _MATERIALIZED_PC_SASS_SQL: dict[str, str] = {
        "pc_sass": (
            "INSERT INTO pc_sass "
            "WITH agg AS ("
            "  SELECT func, pc_offset, role, stall, SUM(samples) AS samples "
            "  FROM pc_agg GROUP BY func, pc_offset, role, stall"
            "), fn_tot AS ("
            "  SELECT func, SUM(samples) AS fn_samples FROM agg GROUP BY func"
            ") "
            "SELECT "
            "  a.func AS func, "
            "  a.pc_offset AS pc_offset, "
            "  CASE WHEN a.pc_offset >= 0 THEN printf('0x%04x', a.pc_offset) ELSE printf('-0x%04x', -a.pc_offset) END AS pc_hex, "
            "  a.role AS role, "
            "  a.stall AS stall, "
            "  a.samples AS samples, "
            "  ROUND(100.0 * a.samples / NULLIF(t.fn_samples, 0), 4) AS pct_of_func, "
            "  COALESCE(s.text, '') AS inst, "
            "  s.ctl_stall AS ctl_stall, "
            "  s.ctl_yield AS ctl_yield, "
            "  s.ctl_wb AS ctl_wb, "
            "  s.ctl_rb AS ctl_rb, "
            "  s.ctl_wait_mask AS ctl_wait_mask, "
            "  COALESCE(s.op, '') AS op "
            "FROM agg a "
            "JOIN fn_tot t ON a.func = t.func "
            "LEFT JOIN sass s ON a.func = s.func AND a.pc_offset = s.pc_offset "
            "ORDER BY a.samples DESC, a.pc_offset ASC"
        ),
        "pc_sass_by_role": (
            "INSERT INTO pc_sass_by_role "
            "WITH agg AS ("
            "  SELECT func, role, pc_offset, stall, SUM(samples) AS samples "
            "  FROM pc_agg GROUP BY func, role, pc_offset, stall"
            "), role_tot AS ("
            "  SELECT func, role, SUM(samples) AS role_samples FROM agg GROUP BY func, role"
            "), fn_tot AS ("
            "  SELECT func, SUM(samples) AS fn_samples FROM agg GROUP BY func"
            ") "
            "SELECT "
            "  a.func AS func, "
            "  a.role AS role, "
            "  a.pc_offset AS pc_offset, "
            "  CASE WHEN a.pc_offset >= 0 THEN printf('0x%04x', a.pc_offset) ELSE printf('-0x%04x', -a.pc_offset) END AS pc_hex, "
            "  a.stall AS stall, "
            "  a.samples AS samples, "
            "  ROUND(100.0 * a.samples / NULLIF(rt.role_samples, 0), 4) AS pct_of_role, "
            "  ROUND(100.0 * a.samples / NULLIF(ft.fn_samples, 0), 4) AS pct_of_func, "
            "  COALESCE(s.text, '') AS inst, "
            "  s.ctl_stall AS ctl_stall, "
            "  s.ctl_yield AS ctl_yield, "
            "  s.ctl_wb AS ctl_wb, "
            "  s.ctl_rb AS ctl_rb, "
            "  s.ctl_wait_mask AS ctl_wait_mask, "
            "  COALESCE(s.op, '') AS op "
            "FROM agg a "
            "JOIN role_tot rt ON a.func = rt.func AND a.role = rt.role "
            "JOIN fn_tot ft ON a.func = ft.func "
            "LEFT JOIN sass s ON a.func = s.func AND a.pc_offset = s.pc_offset "
            "ORDER BY a.func ASC, a.role ASC, a.samples DESC, a.pc_offset ASC"
        ),
    }

    _FIXED_TABLE_DDL: dict[str, str] = {
        "launches": "CREATE TABLE IF NOT EXISTS launches(kind TEXT, range_idx INT, kernel TEXT, samples INT, wall_us REAL)",
        "pc": "CREATE TABLE IF NOT EXISTS pc(sm_id INT, slot INT, die INT, unit INT, gpc INT, tpc INT, seq INT, pkt_idx INT, pc INT, pc_offset INT, warp INT, smsp INT, stall_key INT, stall TEXT, not_issued INT, func TEXT, role TEXT)",
        "pc_agg": "CREATE TABLE IF NOT EXISTS pc_agg(sm_id INT, slot INT, die INT, warp INT, func TEXT, pc_offset INT, stall_key INT, stall TEXT, not_issued INT, samples INT, role TEXT)",
        "units_meta": "CREATE TABLE IF NOT EXISTS units_meta(counter_idx INT, metric TEXT, num_units INT, max_recs INT, scale REAL, exact INT, dies INT, unit_domain TEXT, per_sm_divisor REAL)",
        "units": "CREATE TABLE IF NOT EXISTS units(seg INT, range_idx INT, t_start_ns INT, t_end_ns INT, counter_idx INT, metric TEXT, unit_idx INT, slot INT, die INT, raw_val INT, val REAL)",
        "sass": "CREATE TABLE IF NOT EXISTS sass(func TEXT, pc_offset INT, op TEXT, text TEXT, hex TEXT, ctl_hex TEXT, ctl_stall INT, ctl_yield INT, ctl_wb INT, ctl_rb INT, ctl_wait_mask INT)",
        "pc_sass": "CREATE TABLE IF NOT EXISTS pc_sass(func TEXT, pc_offset INT, pc_hex TEXT, role TEXT, stall TEXT, samples INT, pct_of_func REAL, inst TEXT, ctl_stall INT, ctl_yield INT, ctl_wb INT, ctl_rb INT, ctl_wait_mask INT, op TEXT)",
        "pc_sass_by_role": "CREATE TABLE IF NOT EXISTS pc_sass_by_role(func TEXT, role TEXT, pc_offset INT, pc_hex TEXT, stall TEXT, samples INT, pct_of_role REAL, pct_of_func REAL, inst TEXT, ctl_stall INT, ctl_yield INT, ctl_wb INT, ctl_rb INT, ctl_wait_mask INT, op TEXT)",
        "op_marks": "CREATE TABLE IF NOT EXISTS op_marks(sm_id INT, op_id INT, t_ns INT, pm0 INT, pm1 INT, pm2 INT, pm3 INT)",
    }

    def _ensure_table_schema(self, con: sqlite3.Connection, name: str) -> None:
        """Create table DDL without populating millions of rows (used by sqlite_master / PRAGMA table_info)."""
        if name in self._schema_tables or name in self._loaded_tables:
            return
        if name in self._FIXED_TABLE_DDL:
            con.execute(self._FIXED_TABLE_DDL[name])
            self._schema_tables.add(name)
            return
        sch = self.schema()
        cols = sch.get(name)
        if not cols:
            return
        if name == "samples":
            col_ddl = ", ".join(f'"{c}" {"INT" if c in ("idx","range","t_start_ns","t_end_ns") else "REAL"}' for c in cols)
            con.execute(f"CREATE TABLE IF NOT EXISTS samples({col_ddl})")
            self._schema_tables.add("samples")
        else:
            # Tiny manifest-backed tables (ops, tensors, floors, roles)
            self._load_table(con, name)
            self._schema_tables.add(name)

    @staticmethod
    def _referenced_sql_tables(query: str) -> tuple[set[str], set[str]]:
        """Return `(data_tables, schema_only_tables)` referenced by SQL `query`.

        Avoids false-matching table aliases (e.g. `FROM pc_agg pc`) or column names (e.g. `SELECT pc`)
        so querying `pc_agg` never eagerly materializes the raw multi-million-row `pc` SQLite table.
        """
        cleaned = re.sub(r"--[^\n]*", " ", query)
        cleaned = re.sub(r"/\*.*?\*/", " ", cleaned, flags=re.S)
        cleaned = re.sub(r"'(?:''|[^'])*'", " '' ", cleaned)
        ql = cleaned.lower()

        all_set = set(Run._ALL_TABLES)
        data_tables: set[str] = set()
        schema_tables: set[str] = set()

        for m in re.finditer(r"table_info\s*\(\s*[\"'`\[]?([a-z_][a-z0-9_]*)[\"'`\]]?\s*\)", query.lower()):
            if m.group(1) in all_set:
                schema_tables.add(m.group(1))

        for m in re.finditer(r"\b(?:from|join|into|update)\s+[\"'`\[]?([a-z_][a-z0-9_]*)[\"'`\]]?", ql):
            t = m.group(1)
            if t in all_set:
                data_tables.add(t)

        stop = "where|group|order|having|limit|union|intersect|except|join|left|right|inner|outer|cross|on|using|set|values"
        for m in re.finditer(r"\bfrom\s+([^;()]+)", ql):
            parts = re.split(rf"\b(?:{stop})\b", m.group(1), maxsplit=1)[0]
            for item in parts.split(","):
                toks = re.findall(r"[\"'`\[]?([a-z_][a-z0-9_]*)[\"'`\]]?", item)
                if toks and toks[0] in all_set:
                    data_tables.add(toks[0])

        if "sqlite_master" in ql or "sqlite_schema" in ql:
            schema_tables.update(all_set - data_tables)

        return data_tables, schema_tables

    def _build_db(self, tables: set[str] | None = None, *, schema_only: set[str] | None = None) -> sqlite3.Connection:
        if self._db is None:
            self._db = sqlite3.connect(":memory:")
            self._db.row_factory = sqlite3.Row
        if schema_only:
            for t in self._ALL_TABLES:
                if t in schema_only and (tables is None or t not in tables):
                    self._ensure_table_schema(self._db, t)
        want = self._ALL_TABLES if tables is None else [t for t in self._ALL_TABLES if t in tables]
        for t in want:
            self._load_table(self._db, t)
        return self._db

    def sql(self, query: str) -> list[dict[str, Any]]:
        """Run any SQL query over pc_agg, pc, pc_sass, pc_sass_by_role, samples, units, units_meta, sass, launches, ops, tensors (lazy-loaded)."""
        data_t, schema_t = self._referenced_sql_tables(query)
        con = self._build_db(data_t, schema_only=schema_t)
        cur = con.execute(query)
        return [dict(r) for r in cur.fetchall()]

    def pc_hotblocks(
        self,
        role: str | None = None,
        *,
        func: str | None = None,
        block_bytes: int = 512,
        l1i_bytes: int = 32768,
        top: int | None = None,
    ) -> list[dict[str, Any]]:
        """Aggregate hot aligned code blocks and L1I modulo set-aliasing from materialized `pc_sass_by_role`.

        Args:
            role: Optional exact role filter (e.g. `"D"`, `"ML"`).
            func: Optional kernel name exact/substring filter.
            block_bytes: Code-block alignment size in bytes (default `512`).
            l1i_bytes: L1I cache modulo window in bytes for set-conflict grouping (default `32768` = 32 KB).
            top: Optional maximum number of hottest blocks to return.
        """
        if block_bytes <= 0:
            raise ValueError(f"block_bytes must be > 0, got {block_bytes}")
        if l1i_bytes <= 0:
            raise ValueError(f"l1i_bytes must be > 0, got {l1i_bytes}")
        rows = self.sql("SELECT func, role, pc_offset, stall, samples FROM pc_sass_by_role")
        if role is not None:
            rows = [r for r in rows if r["role"] == role]
        if func is not None and func != "":
            rows = [r for r in rows if r["func"] == func or func in r["func"]]
        if not rows:
            return []

        scope_tot: dict[tuple[str, str], int] = {}
        blk_samples: dict[tuple[str, str, int], int] = {}
        blk_no_inst: dict[tuple[str, str, int], int] = {}
        blk_pcs: dict[tuple[str, str, int], set[int]] = {}
        blk_stalls: dict[tuple[str, str, int], dict[str, int]] = {}
        set_blocks: dict[tuple[str, str, int], set[int]] = {}

        for r in rows:
            fn = str(r["func"])
            rl = str(r["role"])
            off = int(r["pc_offset"])
            st = str(r["stall"])
            n = int(r["samples"])
            baddr = (off // block_bytes) * block_bytes
            lset = (baddr % l1i_bytes) // block_bytes
            sk = (fn, rl)
            bk = (fn, rl, baddr)
            scope_tot[sk] = scope_tot.get(sk, 0) + n
            blk_samples[bk] = blk_samples.get(bk, 0) + n
            if st == "no_instructions":
                blk_no_inst[bk] = blk_no_inst.get(bk, 0) + n
            blk_pcs.setdefault(bk, set()).add(off)
            sm = blk_stalls.setdefault(bk, {})
            sm[st] = sm.get(st, 0) + n
            set_blocks.setdefault((fn, rl, lset), set()).add(baddr)

        out: list[dict[str, Any]] = []
        for (fn, rl, baddr), n in sorted(blk_samples.items(), key=lambda kv: (-kv[1], kv[0][2], kv[0][0], kv[0][1])):
            bk = (fn, rl, baddr)
            lset = (baddr % l1i_bytes) // block_bytes
            ni = blk_no_inst.get(bk, 0)
            stot = scope_tot[(fn, rl)]
            st_map = blk_stalls[bk]
            top_st = max(st_map.keys(), key=lambda k: st_map[k]) if st_map else ""
            out.append({
                "func": fn,
                "role": rl,
                "block_addr": baddr,
                "block_hex": f"0x{baddr:04x}" if baddr >= 0 else f"-0x{-baddr:04x}",
                "block_bytes": block_bytes,
                "l1i_set": lset,
                "l1i_set_alias_blocks": len(set_blocks[(fn, rl, lset)]),
                "samples": n,
                "pct_of_scope": round(100.0 * n / stot, 4) if stot > 0 else 0.0,
                "no_inst_samples": ni,
                "no_inst_pct": round(100.0 * ni / n, 4) if n > 0 else 0.0,
                "top_stall": top_st,
                "n_pcs": len(blk_pcs[bk]),
            })
        return out[:top] if (top is not None and top > 0) else out

    def export_npz(self, path: str | Path) -> Path:
        arrays: dict[str, Any] = {}
        pc = self.pc()
        if len(pc):
            arrays["pc"] = pc
        s = self.samples()
        for k, v in s.items():
            arrays[f"samples__{k}"] = v
        u = self.units()
        if u:
            arrays["units__t_start_ns"] = u.t_start_ns
            arrays["units__t_end_ns"] = u.t_end_ns
            for i, c in enumerate(u.counters):
                arrays[f"units__{i}__values"] = c.values
                arrays[f"units__{i}__slots"] = c.valid_slots
        out = Path(path)
        np.savez_compressed(out, **arrays)
        return out


def open(path: str | Path, tag: str | None = None, arch: str = "auto") -> Run:
    return Run(path, tag=tag, arch=arch)
