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
from .pma import decode_pma, raw_pma_packets
from .lopdata import decode_units_bin, decode_lopdata_xor, stack_unit_series, UnitSeries

_SASS_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(.+?)\s*;(?:\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/)?")
_RANGE_NUM_RE = re.compile(r"_r(\d+)$")


def _range_num(p: Path) -> int:
    m = _RANGE_NUM_RE.search(p.stem)
    return int(m.group(1)) if m else 0


def _sorted_range_files(paths: list[Path]) -> list[Path]:
    return sorted(paths, key=lambda p: (_range_num(p), p.name))


def parse_sass_text(text: str) -> list[dict[str, Any]]:
    """Parse `cuobjdump --dump-sass` text into deduplicated (func, pc_offset, op, text, hex)."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    cur_fn = "?"
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Function :"):
            cur_fn = s.split(":", 1)[1].strip()
            continue
        m = _SASS_RE.search(s)
        if m:
            off = int(m.group(1), 16)
            key = (cur_fn, off)
            if key in seen:
                continue
            seen.add(key)
            txt = " ".join(m.group(2).split())
            toks = txt.split()
            op = toks[1] if (toks and toks[0].startswith("@")) else (toks[0] if toks else "")
            rows.append({"func": cur_fn, "pc_offset": off, "op": op, "text": txt, "hex": m.group(3) or ""})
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
        self._sass_cache: list[dict[str, Any]] | None = None
        self._roles_override: list[dict[str, Any]] | None = None
        self._units_cache: dict[Path, UnitSeries] = {}
        self._db: sqlite3.Connection | None = None
        self._loaded_tables: set[str] = set()

    def launches(self) -> list[dict[str, Any]]:
        lf = self.dir / f"{self.tag}_launches.jsonl"
        if not lf.exists():
            return []
        return [json.loads(line) for line in lf.read_text().splitlines() if line.strip()]

    def raw_pma(self) -> np.ndarray:
        p = self.dir / f"{self.tag}_pma.bin"
        return raw_pma_packets(p) if p.exists() else np.empty((0, 32), dtype=np.uint8)

    def pc(self) -> np.ndarray:
        """Return exact joint PC samples structured array (sm_id, gpc, tpc, warp, seq, pc, pc_offset, stall_key, not_issued)."""
        if self._pc_cache is None:
            p = self.dir / f"{self.tag}_pma.bin"
            csvs = _sorted_range_files(list(self.dir.glob(f"{self.tag}_pc_r*.csv")))
            kernel = next((r.get("kernel", "") for r in self.launches() if r.get("kind") == "pc" and r.get("kernel")), "")
            sass_rows = self.sass()
            if kernel and sass_rows:
                matched_rows = [r for r in sass_rows if kernel in r["func"]]
                use_rows = matched_rows if matched_rows else sass_rows
            else:
                use_rows = sass_rows
            sass_offs: set[int] | None = {r["pc_offset"] for r in use_rows} if use_rows else None
            self._pc_cache = (
                decode_pma(p, arch=self.arch, cupti_csv=csvs or None,
                           kernel=kernel, sass_offsets=sass_offs, sass_rows=use_rows or None)
                if p.exists() else (np.empty(0), {}, {})
            )
        return self._pc_cache[0]

    def stall_keymap(self) -> dict[int, str]:
        if self._pc_cache is None:
            self.pc()
        return self._pc_cache[2] if self._pc_cache else {}

    def topology(self) -> dict[str, Any]:
        if self._pc_cache is None:
            self.pc()
        base = dict(self._pc_cache[1]) if self._pc_cache else {}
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
        or loads a single launch when `range_idx` / `launch` is specified.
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
        or selects a single launch when `range_idx` / `launch` is provided.

        Examples:
            run.units()                                   -> stacked UnitSeries across all launches
            run.units(0) / run.units(launch=0)            -> UnitSeries for launch 0
            run.units("sm__cycles_elapsed.sum")           -> UnitCounter stacked across all launches
            run.units("sm__cycles_elapsed.sum", launch=2) -> UnitCounter for launch 2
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
                matches = [f for f in ufiles if _range_num(f) == range_idx]
                if not matches:
                    raise FileNotFoundError(f"No units file for range {range_idx}")
                target = matches[0]
                series = self._units_cache.get(target)
                if series is None:
                    series = decode_units_bin(target)
                    series.range_idx = np.full(len(series.t_start_ns), range_idx, dtype=np.int64)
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
                        s_i = self._units_cache.get(f)
                        if s_i is None:
                            s_i = decode_units_bin(f)
                            self._units_cache[f] = s_i
                        decoded.append(s_i)
                        rids.append(_range_num(f))
                    series = stack_unit_series(decoded, rids)
                    self._units_cache[stack_key] = series
        else:
            # Fallback: raw cdi_init/cdi_post pair
            inits = _sorted_range_files(list(self.dir.glob(f"{self.tag}_cdi_init_r*.bin")))
            posts = _sorted_range_files(list(self.dir.glob(f"{self.tag}_cdi_post_r*.bin")))
            if inits and posts:
                target = posts[0]
                series = self._units_cache.get(target)
                if series is None:
                    series = decode_lopdata_xor(inits[0], posts[0])
                    self._units_cache[target] = series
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

    def label_roles(self, roles: dict[str, tuple[Any, ...]] | list[dict[str, Any]]) -> "Run":
        """Register PC-offset role intervals programmatically to populate `pc.role`, `pc_agg.role`, and `roles` table.

        Accepts either:
        - `dict[str, (pc_start, pc_end)]` (or 3-tuple `(pc_start, pc_end, func)`), e.g.:
          `r.label_roles({'Role_D': (0x0250, 0x4600), 'Role_M': (0x4600, 0x5600), 'Role_L': (0x6400, 0x6c00)})`
        - `list[dict]` matching manifest format: `[{"name": ..., "pc_start": ..., "pc_end": ...[, "func": ...]}]`
        """
        norm: list[dict[str, Any]] = []
        if isinstance(roles, dict):
            for name, bounds in roles.items():
                if not isinstance(bounds, (tuple, list)) or len(bounds) < 2:
                    raise ValueError(f"Role {name!r} bounds must be (pc_start, pc_end[, func]), got {bounds!r}")
                item: dict[str, Any] = {"name": str(name), "pc_start": bounds[0], "pc_end": bounds[1]}
                if len(bounds) >= 3 and bounds[2]:
                    item["func"] = str(bounds[2])
                norm.append(item)
        elif isinstance(roles, list):
            for item in roles:
                if not isinstance(item, dict) or "pc_start" not in item or "pc_end" not in item:
                    raise ValueError(f"Each role dict must contain 'pc_start' and 'pc_end', got {item!r}")
                norm.append(dict(item))
        else:
            raise TypeError(f"roles must be dict or list[dict], got {type(roles).__name__}")
        self._roles_override = norm
        if self._db is not None:
            for tbl in ("pc", "pc_agg", "roles"):
                if tbl in self._loaded_tables:
                    self._db.execute(f"DROP TABLE IF EXISTS {tbl}")
                    self._loaded_tables.discard(tbl)
        return self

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

    def floors(self, range_idx: int = -1, *, launch: int | None = None) -> dict[str, Any]:
        """Return a normalized 3-floor summary dict for a captured launch (`range_idx=-1` = last launch).

        Joins `manifest()['floors']` (when present) against captured `P=1` SM / L1TEX / LTS / DRAM counters,
        computing `cmfu_active`, `cmfu_elapsed`, `cmfu_slowest_sm`, `skew`, `xbar_bytes_per_clk_sm`,
        `d_star_ratio`, `l2_star_ratio`, and (when `@l2-miss` / `@l2-hit` counters are present)
        eviction-priority `l2_miss_bytes` / `l2_hit_bytes` (`evict_last` = PERSISTING, `evict_normal`,
        `evict_normal_demote`, `evict_first`, plus `dram_fill_device`).
        """
        idx = launch if launch is not None else range_idx
        u_all = self.units()
        s_all = self.samples()
        rids: list[int] = []
        if u_all is not None and u_all.range_idx is not None and len(u_all.range_idx):
            rids = sorted({int(x) for x in u_all.range_idx.tolist()})
        elif s_all and "range" in s_all and len(s_all["range"]):
            rids = sorted({int(x) for x in s_all["range"].tolist()})
        else:
            rids = sorted({int(r.get("range", 0)) for r in self.launches() if r.get("kind") in ("range", "pm")})
        if not rids:
            raise FileNotFoundError(f"No samples or units data available in {self.dir}")
        if idx < 0:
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
        if active_sm is not None and active_max_sm and active_max_sm > 0:
            nz = active_sm[active_sm > 0]
            out["skew"] = (1.0 - float(nz.mean()) / active_max_sm) if len(nz) else 0.0

        dram_rd = _total("dram__bytes_read.sum")
        dram_wr = _total("dram__bytes_write.sum")
        xbar_rd = _total("l1tex__m_xbar2l1tex_read_bytes.sum")
        l2_rd_sec = _total("lts__t_sectors_srcunit_tex_op_read.sum")
        l2_wr_sec = _total("lts__t_sectors_srcunit_tex_op_write.sum")
        l2_red_sec = _total("lts__t_sectors_srcunit_tex_op_red.sum")
        l2_rd = l2_rd_sec * 32.0 if l2_rd_sec is not None else None

        if dram_rd is not None:
            out["dram_read_bytes"] = dram_rd
        if dram_wr is not None:
            out["dram_write_bytes"] = dram_wr
        if xbar_rd is not None:
            out["xbar_read_bytes"] = xbar_rd
            if active_sum is not None and active_sum > 0:
                out["xbar_bytes_per_clk_sm"] = xbar_rd / active_sum
        if l2_rd is not None:
            out["l2_read_bytes"] = l2_rd
        if l2_wr_sec is not None:
            out["l2_write_bytes"] = l2_wr_sec * 32.0
        if l2_red_sec is not None:
            out["l2_red_bytes"] = l2_red_sec * 32.0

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

        raw_f = self.manifest().get("floors")
        mf: dict[str, Any] = {}
        if isinstance(raw_f, dict):
            mf = raw_f
        elif isinstance(raw_f, list) and raw_f:
            matched = next((r for r in raw_f if isinstance(r, dict) and r.get("range_idx") == rid), None)
            if matched is not None:
                mf = matched
            else:
                cand = raw_f[idx] if (-len(raw_f) <= idx < len(raw_f)) else raw_f[0]
                if isinstance(cand, dict):
                    mf = cand

        if mf:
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

            if d_star is not None:
                out["d_star_bytes"] = d_star
                if dram_rd is not None:
                    out["d_star_ratio"] = dram_rd / d_star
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
                if xbar_star is not None and l2_rd is not None:
                    out["l2_star_ratio"] = l2_rd / l2_star
                    out["l2_star_metric"] = "lts__t_sectors_srcunit_tex_op_read.sum"
                elif xbar_rd is not None:
                    out["l2_star_ratio"] = xbar_rd / l2_star
                    out["l2_star_metric"] = "l1tex__m_xbar2l1tex_read_bytes.sum"
                elif l2_rd is not None:
                    out["l2_star_ratio"] = l2_rd / l2_star
                    out["l2_star_metric"] = "lts__t_sectors_srcunit_tex_op_read.sum"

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
        return {
            "dir": str(self.dir),
            "tag": self.tag,
            "capture": self._meta,
            "launches": self.launches(),
            "raw_pma_packets": int(len(self.raw_pma())),
            "pc_samples": int(len(self.pc())),
            "topology": {k: v for k, v in self.topology().items() if not k.startswith("unit_to_")},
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
            "sass_instructions": len(self.sass()),
            "op_marks": len(self.op_marks()),
            "has_manifest": (self.dir / "manifest.json").exists(),
        }

    def info(self) -> dict[str, Any]:
        """Alias for `meta()`, symmetric with the `argus info <dir>` CLI command."""
        return self.meta()

    def _pc_off_to_fn(self) -> tuple[dict[int, str], str]:
        off_to_fn: dict[int, str] = {}
        for cf in sorted(self.dir.glob(f"{self.tag}_pc_r*.csv")):
            with cf.open(newline="") as f:
                for row in csv.DictReader(f):
                    fn = row.get("func", "")
                    if fn and fn != "?":
                        off_to_fn.setdefault(int(row["pc_offset"]), fn)
        def_fn = next((r.get("kernel", "") for r in self.launches() if r.get("kind") == "pc" and r.get("kernel")), "")
        if not def_fn:
            uniq = set(off_to_fn.values())
            if len(uniq) == 1:
                def_fn = next(iter(uniq))
        return off_to_fn, def_fn

    def _raw_roles(self) -> list[dict[str, Any]]:
        if self._roles_override is not None:
            return self._roles_override
        raw = self.manifest().get("roles", [])
        return raw if isinstance(raw, list) else []

    def _role_ranges(self) -> list[tuple[str, int, int, str, bool]]:
        """Parse `label_roles(...)` or `manifest['roles']` PC ranges into (name, pc_start, pc_end, func, inclusive_end)."""
        raw = self._raw_roles()
        if not raw:
            return []
        parsed: list[tuple[str, int, int, str]] = []
        for r in raw:
            if not isinstance(r, dict) or "pc_start" not in r or "pc_end" not in r:
                continue
            ps = int(r["pc_start"], 0) if isinstance(r["pc_start"], str) else int(r["pc_start"])
            pe = int(r["pc_end"], 0) if isinstance(r["pc_end"], str) else int(r["pc_end"])
            parsed.append((str(r.get("name", "")), ps, pe, str(r.get("func", ""))))
        starts = {ps for _, ps, _, _ in parsed}
        return [(nm, ps, pe, fn, pe not in starts) for nm, ps, pe, fn in parsed]

    def _map_roles(self, offsets: list[int], funcs: Any) -> Any:
        ranges = self._role_ranges()
        if not ranges:
            return itertools.repeat("")
        cache: dict[tuple[int, str], str] = {}
        out: list[str] = []
        for off, fn in zip(offsets, funcs):
            key = (off, fn)
            hit = cache.get(key)
            if hit is None:
                hit = ""
                for nm, ps, pe, rfn, incl in ranges:
                    if rfn and rfn not in fn:
                        continue
                    if (ps <= off <= pe) if incl else (ps <= off < pe):
                        hit = nm
                        break
                cache[key] = hit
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
            con.execute("CREATE TABLE launches(kind TEXT, range_idx INT, kernel TEXT, samples INT, wall_us REAL)")
            con.executemany(
                "INSERT INTO launches VALUES (?,?,?,?,?)",
                [(r.get("kind",""), r.get("range",0), r.get("kernel",""), r.get("samples",0), r.get("wall_us",0.0)) for r in self.launches()],
            )
        elif name == "pc":
            pc = self.pc()
            km = self.stall_keymap()
            off_to_fn, def_fn = self._pc_off_to_fn()
            uniq_fns = set(off_to_fn.values()) | ({def_fn} if def_fn else set())
            con.execute(
                "CREATE TABLE pc(sm_id INT, slot INT, die INT, unit INT, gpc INT, tpc INT, seq INT, pkt_idx INT, "
                "pc INT, pc_offset INT, warp INT, smsp INT, stall_key INT, stall TEXT, not_issued INT, func TEXT, role TEXT)"
            )
            if len(pc):
                sk_list = pc["stall_key"].tolist()
                off_list = pc["pc_offset"].tolist()
                stalls = [km.get(k, f"k{k}") for k in sk_list]
                if not off_to_fn or (len(uniq_fns) == 1):
                    single_fn = next(iter(uniq_fns), def_fn)
                    funcs: Any = itertools.repeat(single_fn)
                else:
                    funcs = [off_to_fn.get(o, def_fn) for o in off_list]
                roles = self._map_roles(off_list, funcs)
                with con:
                    con.executemany(
                        "INSERT INTO pc VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        zip(
                            pc["sm_id"].tolist(), pc["slot"].tolist(), pc["die"].tolist(), pc["unit"].tolist(),
                            pc["gpc"].tolist(), pc["tpc"].tolist(), pc["seq"].tolist(), pc["pkt_idx"].tolist(),
                            pc["pc"].tolist(), off_list, pc["warp"].tolist(), pc["smsp"].tolist(),
                            sk_list, stalls, pc["not_issued"].tolist(), funcs, roles,
                        ),
                    )
            con.execute("CREATE INDEX idx_pc_func_off ON pc(func, pc_offset)")
        elif name == "pc_agg":
            pc = self.pc()
            km = self.stall_keymap()
            off_to_fn, def_fn = self._pc_off_to_fn()
            con.execute(
                "CREATE TABLE pc_agg(sm_id INT, slot INT, die INT, warp INT, func TEXT, "
                "pc_offset INT, stall_key INT, stall TEXT, not_issued INT, samples INT, role TEXT)"
            )
            if len(pc):
                sm_a = pc["sm_id"]
                off_a = pc["pc_offset"]
                wp_a = pc["warp"]
                sk_a = pc["stall_key"]
                ni_a = pc["not_issued"]
                off_min = int(off_a.min())
                off_span = int(off_a.max()) - off_min
                if off_span < (1 << 40) and int(sm_a.min()) >= 0 and int(sm_a.max()) < 1024:
                    keys = (
                        ((off_a - off_min).astype(np.uint64) << np.uint64(23))
                        | (sm_a.astype(np.uint64) << np.uint64(13))
                        | (wp_a.astype(np.uint64) << np.uint64(7))
                        | (sk_a.astype(np.uint64) << np.uint64(1))
                        | ni_a.astype(np.uint64)
                    )
                    _, first_idx, counts = np.unique(keys, return_index=True, return_counts=True)
                else:
                    key_dt = np.dtype([
                        ("sm_id", np.int16), ("warp", np.uint8), ("pc_offset", np.int64),
                        ("stall_key", np.uint8), ("not_issued", np.uint8),
                    ])
                    karr = np.empty(len(pc), dtype=key_dt)
                    karr["sm_id"] = sm_a
                    karr["warp"] = wp_a
                    karr["pc_offset"] = off_a
                    karr["stall_key"] = sk_a
                    karr["not_issued"] = ni_a
                    _, first_idx, counts = np.unique(karr, return_index=True, return_counts=True)
                u_pc = pc[first_idx]
                u_sk = u_pc["stall_key"].tolist()
                u_off = u_pc["pc_offset"].tolist()
                u_stalls = [km.get(k, f"k{k}") for k in u_sk]
                uniq_fns = set(off_to_fn.values()) | ({def_fn} if def_fn else set())
                if not off_to_fn or (len(uniq_fns) == 1):
                    u_funcs: Any = itertools.repeat(next(iter(uniq_fns), def_fn))
                else:
                    u_funcs = [off_to_fn.get(o, def_fn) for o in u_off]
                u_roles = self._map_roles(u_off, u_funcs)
                with con:
                    con.executemany(
                        "INSERT INTO pc_agg VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        zip(
                            u_pc["sm_id"].tolist(), u_pc["slot"].tolist(), u_pc["die"].tolist(),
                            u_pc["warp"].tolist(), u_funcs, u_off, u_sk, u_stalls,
                            u_pc["not_issued"].tolist(), counts.tolist(), u_roles,
                        ),
                    )
            con.execute("CREATE INDEX idx_pc_agg_func_off ON pc_agg(func, pc_offset)")
        elif name == "samples":
            s = self.samples()
            if s:
                cols = list(s.keys())
                safe = [re.sub(r"[^A-Za-z0-9_]", "_", c) for c in cols]
                col_ddl = ", ".join(f'"{sc}" {"INT" if c in ("idx","range","t_start_ns","t_end_ns") else "REAL"}' for c, sc in zip(cols, safe))
                con.execute(f"CREATE TABLE samples({col_ddl})")
                ph = ",".join("?" * len(cols))
                col_lists = [s[c].tolist() for c in cols]
                con.executemany(f"INSERT INTO samples VALUES ({ph})", zip(*col_lists))
        elif name == "units_meta":
            u = self.units()
            dies = 2 if self._is_dual_die(u) else 1
            con.execute(
                "CREATE TABLE units_meta(counter_idx INT, metric TEXT, num_units INT, max_recs INT, "
                "scale REAL, exact INT, dies INT, unit_domain TEXT, per_sm_divisor REAL)"
            )
            if u:
                con.executemany(
                    "INSERT INTO units_meta VALUES (?,?,?,?,?,?,?,?,?)",
                    [(ci, c.metric, c.num_units, c.max_recs, c.scale, int(c.exact), dies, c.unit_domain, c.per_sm_divisor)
                     for ci, c in enumerate(u.counters)],
                )
        elif name == "units":
            u = self.units()
            dual_die = self._is_dual_die(u)
            con.execute("CREATE TABLE units(seg INT, range_idx INT, t_start_ns INT, t_end_ns INT, counter_idx INT, metric TEXT, unit_idx INT, slot INT, die INT, raw_val INT, val REAL)")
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
            con.execute("CREATE TABLE sass(func TEXT, pc_offset INT, op TEXT, text TEXT, hex TEXT)")
            con.executemany("INSERT INTO sass VALUES (?,?,?,?,?)",
                            [(r["func"], r["pc_offset"], r["op"], r["text"], r["hex"]) for r in self.sass()])
            con.execute("CREATE INDEX idx_sass_func_off ON sass(func, pc_offset)")
            con.execute("CREATE INDEX idx_sass_off ON sass(pc_offset)")
        elif name == "op_marks":
            con.execute("CREATE TABLE op_marks(sm_id INT, op_id INT, t_ns INT, pm0 INT, pm1 INT, pm2 INT, pm3 INT)")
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
        con.execute(f"CREATE TABLE {table}({ddl})")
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
        "sass": ["func", "pc_offset", "op", "text", "hex"],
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
        for t in ("units_meta", "units", "sass", "op_marks"):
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

    _ALL_TABLES = ("launches", "pc", "pc_agg", "samples", "units_meta", "units", "sass", "op_marks", "ops", "tensors", "floors", "roles")

    def _build_db(self, tables: set[str] | None = None) -> sqlite3.Connection:
        if self._db is None:
            self._db = sqlite3.connect(":memory:")
            self._db.row_factory = sqlite3.Row
        want = self._ALL_TABLES if tables is None else [t for t in self._ALL_TABLES if t in tables]
        for t in want:
            self._load_table(self._db, t)
        return self._db

    def sql(self, query: str) -> list[dict[str, Any]]:
        """Run any SQL query over pc, samples, units, units_meta, sass, launches, ops, tensors (lazy-loaded)."""
        ql = query.lower()
        if "sqlite_master" in ql or "sqlite_schema" in ql:
            con = self._build_db(None)
        else:
            toks = set(re.findall(r"[a-z_][a-z0-9_]*", ql))
            con = self._build_db(toks & set(self._ALL_TABLES))
        cur = con.execute(query)
        return [dict(r) for r in cur.fetchall()]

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
