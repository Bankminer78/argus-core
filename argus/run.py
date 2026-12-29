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
from .lopdata import decode_units_bin, decode_lopdata_xor, UnitSeries

_SASS_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+(.+?)\s*;(?:\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/)?")


def parse_sass(path: str | Path) -> list[dict[str, Any]]:
    """Parse `cuobjdump --dump-sass` output into deduplicated (func, pc_offset, op, text, hex)."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    cur_fn = "?"
    for line in Path(path).read_text(errors="replace").splitlines():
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
            csvs = sorted(self.dir.glob(f"{self.tag}_pc_r*.csv"))
            kernel = next((r.get("kernel", "") for r in self.launches() if r.get("kind") == "pc" and r.get("kernel")), "")
            sass_rows = self.sass()
            if kernel and sass_rows:
                matched_offs = {r["pc_offset"] for r in sass_rows if kernel in r["func"]}
                sass_offs: set[int] | None = matched_offs if matched_offs else {r["pc_offset"] for r in sass_rows}
            elif sass_rows:
                sass_offs = {r["pc_offset"] for r in sass_rows}
            else:
                sass_offs = None
            self._pc_cache = (
                decode_pma(p, arch=self.arch, cupti_csv=csvs[0] if csvs else None,
                           kernel=kernel, sass_offsets=sass_offs)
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
        return self._pc_cache[1] if self._pc_cache else {}

    def samples(self, range_idx: int | None = None) -> dict[str, np.ndarray]:
        """Return exact-int64-timestamped aggregate metrics for a PM or Range capture."""
        pats = [f"{self.tag}_pm_r*.csv", f"{self.tag}_range_r*.csv"]
        files: list[Path] = []
        for pat in pats:
            files.extend(sorted(self.dir.glob(pat)))
        if not files:
            return {}
        if range_idx is not None:
            for f in files:
                if f.stem.endswith(f"_r{range_idx}"):
                    return _read_samples_csv(f)
            raise FileNotFoundError(f"No samples CSV for range {range_idx} in {self.dir}")
        return _read_samples_csv(files[0])

    def units(self, range_idx: int | str | None = None, *, metric: str | None = None) -> Any:
        """Return UnitSight per-unit counter tensors (UnitSeries), or a single UnitCounter if given a metric name.

        Examples:
            run.units()                          -> UnitSeries for first range
            run.units(0) / run.units(range_idx=0)-> UnitSeries for range 0
            run.units("sm__cycles_elapsed.sum")  -> UnitCounter for that metric
            run.units(0, metric="dram__bytes_read.sum") -> UnitCounter for range 0
        """
        if isinstance(range_idx, str):
            metric = range_idx
            range_idx = None
        series: UnitSeries | None = None
        ufiles = sorted(self.dir.glob(f"{self.tag}_units_r*.bin"))
        if ufiles:
            target = ufiles[0]
            if range_idx is not None:
                matches = [f for f in ufiles if f.stem.endswith(f"_r{range_idx}")]
                if not matches:
                    raise FileNotFoundError(f"No units file for range {range_idx}")
                target = matches[0]
            series = self._units_cache.get(target)
            if series is None:
                series = decode_units_bin(target)
                self._units_cache[target] = series
        else:
            # Fallback: raw cdi_init/cdi_post pair
            inits = sorted(self.dir.glob(f"{self.tag}_cdi_init_r*.bin"))
            posts = sorted(self.dir.glob(f"{self.tag}_cdi_post_r*.bin"))
            if inits and posts:
                target = posts[0]
                series = self._units_cache.get(target)
                if series is None:
                    series = decode_lopdata_xor(inits[0], posts[0])
                    self._units_cache[target] = series
        if metric is not None:
            if series is None:
                raise KeyError(f"No units data available in {self.dir} for metric {metric!r}")
            return series[metric]
        return series

    def sass(self) -> list[dict[str, Any]]:
        p = self.dir / "sass.txt"
        return parse_sass(p) if p.exists() else []

    def manifest(self) -> dict[str, Any]:
        p = self.dir / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else {}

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
        return {
            "dir": str(self.dir),
            "tag": self.tag,
            "capture": self._meta,
            "launches": self.launches(),
            "raw_pma_packets": int(len(self.raw_pma())),
            "pc_samples": int(len(self.pc())),
            "topology": {k: v for k, v in self.topology().items() if not k.startswith("unit_to_")},
            "sample_rows": int(len(next(iter(s.values()), []))) if s else 0,
            "sample_metrics": [k for k in s.keys() if k not in ("idx", "t_start_ns", "t_end_ns")],
            "unit_counters": [
                {"metric": c.metric, "num_units": c.num_units, "max_recs": c.max_recs,
                 "segments": int(c.raw_values.shape[0]),
                 "scale": c.scale if math.isfinite(c.scale) else 1.0, "exact": c.exact}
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
                "pc INT, pc_offset INT, warp INT, smsp INT, stall_key INT, stall TEXT, not_issued INT, func TEXT)"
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
                with con:
                    con.executemany(
                        "INSERT INTO pc VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        zip(
                            pc["sm_id"].tolist(), pc["slot"].tolist(), pc["die"].tolist(), pc["unit"].tolist(),
                            pc["gpc"].tolist(), pc["tpc"].tolist(), pc["seq"].tolist(), pc["pkt_idx"].tolist(),
                            pc["pc"].tolist(), off_list, pc["warp"].tolist(), pc["smsp"].tolist(),
                            sk_list, stalls, pc["not_issued"].tolist(), funcs,
                        ),
                    )
            con.execute("CREATE INDEX idx_pc_func_off ON pc(func, pc_offset)")
        elif name == "pc_agg":
            pc = self.pc()
            km = self.stall_keymap()
            off_to_fn, def_fn = self._pc_off_to_fn()
            con.execute(
                "CREATE TABLE pc_agg(sm_id INT, slot INT, die INT, warp INT, func TEXT, "
                "pc_offset INT, stall_key INT, stall TEXT, not_issued INT, samples INT)"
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
                with con:
                    con.executemany(
                        "INSERT INTO pc_agg VALUES (?,?,?,?,?,?,?,?,?,?)",
                        zip(
                            u_pc["sm_id"].tolist(), u_pc["slot"].tolist(), u_pc["die"].tolist(),
                            u_pc["warp"].tolist(), u_funcs, u_off, u_sk, u_stalls,
                            u_pc["not_issued"].tolist(), counts.tolist(),
                        ),
                    )
            con.execute("CREATE INDEX idx_pc_agg_func_off ON pc_agg(func, pc_offset)")
        elif name == "samples":
            s = self.samples()
            if s:
                cols = list(s.keys())
                safe = [re.sub(r"[^A-Za-z0-9_]", "_", c) for c in cols]
                col_ddl = ", ".join(f'"{sc}" {"INT" if c in ("idx","t_start_ns","t_end_ns") else "REAL"}' for c, sc in zip(cols, safe))
                con.execute(f"CREATE TABLE samples({col_ddl})")
                ph = ",".join("?" * len(cols))
                col_lists = [s[c].tolist() for c in cols]
                con.executemany(f"INSERT INTO samples VALUES ({ph})", zip(*col_lists))
        elif name == "units_meta":
            u = self.units()
            dies = 2 if self._is_dual_die(u) else 1
            con.execute("CREATE TABLE units_meta(counter_idx INT, metric TEXT, num_units INT, max_recs INT, scale REAL, exact INT, dies INT)")
            if u:
                con.executemany(
                    "INSERT INTO units_meta VALUES (?,?,?,?,?,?,?)",
                    [(ci, c.metric, c.num_units, c.max_recs, c.scale, int(c.exact), dies) for ci, c in enumerate(u.counters)],
                )
        elif name == "units":
            u = self.units()
            dual_die = self._is_dual_die(u)
            con.execute("CREATE TABLE units(seg INT, t_start_ns INT, t_end_ns INT, counter_idx INT, metric TEXT, unit_idx INT, slot INT, die INT, raw_val INT, val REAL)")
            if u:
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
                    ts = u.t_start_ns[si].tolist()
                    te = u.t_end_ns[si].tolist()
                    slots = c.valid_slots[ui]
                    dies = self._unit_dies(c, ui, slots, dual_die)
                    rv = c.raw_values[si, ui]
                    s_fac = c.scale if np.isfinite(c.scale) else 1.0
                    val = (rv.astype(np.float64) * s_fac).tolist()
                    con.executemany(
                        "INSERT INTO units VALUES (?,?,?,?,?,?,?,?,?,?)",
                        zip(
                            si.tolist(), ts, te, itertools.repeat(ci), itertools.repeat(c.metric),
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

    @staticmethod
    def _create_dynamic_table(con: sqlite3.Connection, table: str, rows: list[dict[str, Any]],
                              base_cols: list[tuple[str, str]], *, default_id: bool = False,
                              hex_int_cols: set[str] | None = None) -> None:
        """Create a SQLite table preserving `base_cols` PLUS all extra scalar columns found in `rows`."""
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

    _ALL_TABLES = ("launches", "pc", "pc_agg", "samples", "units_meta", "units", "sass", "op_marks", "ops", "tensors", "floors")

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
