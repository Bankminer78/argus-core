"""Minimal agent-first Run interface: raw arrays, UnitSight per-unit tensors, manifest, and SQL."""
from __future__ import annotations
import csv
import json
import re
import sqlite3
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
        self._db: sqlite3.Connection | None = None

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
            self._pc_cache = decode_pma(p, arch=self.arch, cupti_csv=csvs[0] if csvs else None) if p.exists() else (np.empty(0), {}, {})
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

    def units(self, range_idx: int | None = None) -> UnitSeries | None:
        """Return UnitSight per-unit counter tensors (SM, SMSP, L1TEX, L2 slice, DRAM channel)."""
        ufiles = sorted(self.dir.glob(f"{self.tag}_units_r*.bin"))
        if ufiles:
            target = ufiles[0]
            if range_idx is not None:
                matches = [f for f in ufiles if f.stem.endswith(f"_r{range_idx}")]
                if not matches:
                    raise FileNotFoundError(f"No units file for range {range_idx}")
                target = matches[0]
            return decode_units_bin(target)
        # Fallback: raw cdi_init/cdi_post pair
        inits = sorted(self.dir.glob(f"{self.tag}_cdi_init_r*.bin"))
        posts = sorted(self.dir.glob(f"{self.tag}_cdi_post_r*.bin"))
        if inits and posts:
            return decode_lopdata_xor(inits[0], posts[0])
        return None

    def sass(self) -> list[dict[str, Any]]:
        p = self.dir / "sass.txt"
        return parse_sass(p) if p.exists() else []

    def manifest(self) -> dict[str, Any]:
        p = self.dir / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else {}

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
                 "segments": int(c.values.shape[0]), "scale": c.scale, "exact": c.exact}
                for c in (u.counters if u else [])
            ],
            "sass_instructions": len(self.sass()),
            "has_manifest": (self.dir / "manifest.json").exists(),
        }

    def _build_db(self) -> sqlite3.Connection:
        if self._db is not None:
            return self._db
        con = sqlite3.connect(":memory:")
        con.row_factory = sqlite3.Row

        # launches
        con.execute("CREATE TABLE launches(kind TEXT, range_idx INT, kernel TEXT, samples INT, wall_us REAL)")
        con.executemany(
            "INSERT INTO launches VALUES (?,?,?,?,?)",
            [(r.get("kind",""), r.get("range",0), r.get("kernel",""), r.get("samples",0), r.get("wall_us",0.0)) for r in self.launches()],
        )

        # pc (include func from pc_r*.csv or launches so joins key cleanly on (func, pc_offset))
        pc = self.pc()
        km = self.stall_keymap()
        off_to_fn: dict[int, str] = {}
        for cf in sorted(self.dir.glob(f"{self.tag}_pc_r*.csv")):
            with cf.open(newline="") as f:
                for row in csv.DictReader(f):
                    fn = row.get("func", "")
                    if fn and fn != "?":
                        off_to_fn.setdefault(int(row["pc_offset"]), fn)
        def_fn = next((r.get("kernel", "") for r in self.launches() if r.get("kind") == "pc" and r.get("kernel")), "")
        con.execute("CREATE TABLE pc(sm_id INT, unit INT, gpc INT, tpc INT, seq INT, pkt_idx INT, pc INT, pc_offset INT, warp INT, smsp INT, stall_key INT, stall TEXT, not_issued INT, func TEXT)")
        if len(pc):
            con.executemany(
                "INSERT INTO pc VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(int(r["sm_id"]), int(r["unit"]), int(r["gpc"]), int(r["tpc"]), int(r["seq"]), int(r["pkt_idx"]),
                  int(r["pc"]), int(r["pc_offset"]), int(r["warp"]), int(r["smsp"]), int(r["stall_key"]),
                  km.get(int(r["stall_key"]), f"k{int(r['stall_key'])}"), int(r["not_issued"]),
                  off_to_fn.get(int(r["pc_offset"]), def_fn)) for r in pc],
            )

        # samples
        s = self.samples()
        if s:
            cols = list(s.keys())
            safe = [re.sub(r"[^A-Za-z0-9_]", "_", c) for c in cols]
            col_ddl = ", ".join(f'"{sc}" {"INT" if c in ("idx","t_start_ns","t_end_ns") else "REAL"}' for c, sc in zip(cols, safe))
            con.execute(f"CREATE TABLE samples({col_ddl})")
            n = len(s[cols[0]])
            ph = ",".join("?" * len(cols))
            con.executemany(f"INSERT INTO samples VALUES ({ph})",
                            [tuple(int(s[c][i]) if c in ("idx","t_start_ns","t_end_ns") else float(s[c][i]) for c in cols) for i in range(n)])

        # units_meta + units (sparse nonzero or full per-unit rows)
        u = self.units()
        con.execute("CREATE TABLE units_meta(counter_idx INT, metric TEXT, num_units INT, max_recs INT, scale REAL, exact INT)")
        con.execute("CREATE TABLE units(seg INT, t_start_ns INT, t_end_ns INT, counter_idx INT, metric TEXT, unit_idx INT, slot INT, raw_val INT, val REAL)")
        if u:
            for ci, c in enumerate(u.counters):
                con.execute("INSERT INTO units_meta VALUES (?,?,?,?,?,?)",
                            (ci, c.metric, c.num_units, c.max_recs, c.scale, int(c.exact)))
                T, U = c.values.shape
                rows = []
                for si in range(T):
                    ts, te = int(u.t_start_ns[si]), int(u.t_end_ns[si])
                    vrow = c.values[si]
                    for ui in range(U):
                        rv = int(vrow[ui])
                        if T <= 8 or rv != 0:  # full for small ranges; sparse nonzero for long waveforms
                            rows.append((si, ts, te, ci, c.metric, ui, int(c.valid_slots[ui]), rv, rv * c.scale))
                con.executemany("INSERT INTO units VALUES (?,?,?,?,?,?,?,?,?)", rows)

        # sass
        con.execute("CREATE TABLE sass(func TEXT, pc_offset INT, op TEXT, text TEXT, hex TEXT)")
        con.executemany("INSERT INTO sass VALUES (?,?,?,?,?)",
                        [(r["func"], r["pc_offset"], r["op"], r["text"], r["hex"]) for r in self.sass()])

        # Optional generic manifest (ops, tensors, symbols)
        man = self.manifest()
        if "ops" in man:
            con.execute("CREATE TABLE ops(id TEXT, name TEXT, kind TEXT, t_start_ns INT, t_end_ns INT, pc_start INT, pc_end INT)")
            con.executemany("INSERT INTO ops VALUES (?,?,?,?,?,?,?)", [
                (str(o.get("id", i)), o.get("name", ""), o.get("kind", ""),
                 o.get("t_start_ns"), o.get("t_end_ns"), o.get("pc_start"), o.get("pc_end"))
                for i, o in enumerate(man["ops"])
            ])
        if "tensors" in man:
            con.execute("CREATE TABLE tensors(name TEXT, addr INT, size_bytes INT, role TEXT)")
            con.executemany("INSERT INTO tensors VALUES (?,?,?,?)", [
                (t.get("name", ""), int(t.get("addr", 0), 0) if isinstance(t.get("addr"), str) else int(t.get("addr", 0)),
                 int(t.get("size_bytes", 0)), t.get("role", ""))
                for t in man["tensors"]
            ])

        self._db = con
        return con

    def sql(self, query: str) -> list[dict[str, Any]]:
        """Run any SQL query over pc, samples, units, units_meta, sass, launches, ops, tensors."""
        cur = self._build_db().execute(query)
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
