"""UnitSight LOPDATA XOR & compact ARGUS_U1 per-unit counter decoder.

Recovers every individual physical hardware unit's counter values (every SM, SMSP,
L1TEX, L2 LTS slice, and DRAM channel/subpartition) for both per-range captures
and sub-microsecond (down to 32 ns on B200) time-series waveforms.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np


def infer_unit_domain(metric: str, num_units: int, max_recs: int, scale: float,
                      sm_count: int = 0) -> tuple[str, float]:
    """Infer physical hardware unit domain and per-SM cycle divisor for a LOPDATA counter.

    Returns `(unit_domain, per_sm_divisor)`:
    - `"smsp"` (`per_sm_divisor=4.0`): e.g. `sm__pipe_tensor_cycles_active.sum` (592 SMSPs on 148-SM B200; divide by 4 for SM-cycles)
    - `"tpc"`  (`per_sm_divisor=1.0`): e.g. `sm__cycles_elapsed.sum` (74 TPCs with scale=2.0 -> total is already SM-cycles; per-SM max = max(val)/2)
    - `"sm"`   (`per_sm_divisor=1.0`): e.g. `sm__cycles_active.sum`, `sm__pipe_tensor_cycles_active_realtime.sum` (148 SMs)
    - `"l1tex"` / `"lts"` / `"dram"` (`per_sm_divisor=1.0`): memory hierarchy units
    """
    m = metric.lower()
    if "dram__" in m or "fbpa__" in m:
        return "dram", 1.0
    if "lts__" in m or (num_units == 184 and max_recs == 192):
        return "lts", 1.0
    if "l1tex__" in m:
        return "l1tex", 1.0
    if "smsp__" in m or (sm_count > 0 and num_units == 4 * sm_count) or (max_recs in (512, 576, 640, 768) and num_units > 256):
        return "smsp", 4.0
    if (sm_count > 0 and num_units * 2 == sm_count) or (abs(scale - 2.0) < 1e-6 and "sm__cycles_elapsed" in m) or (max_recs in (72, 80, 96) and "sm__" in m):
        return "tpc", 1.0
    if "sm__" in m or (sm_count > 0 and num_units == sm_count):
        return "sm", 1.0
    return "other", 1.0


@dataclass
class UnitCounter:
    hash: int
    metric: str
    scale: float
    num_units: int
    max_recs: int
    valid_slots: np.ndarray   # (U,) uint16 exact physical unit slot indices (e.g. 148 of 160 SMs)
    block_count: np.ndarray   # (T,) uint64
    block_sum: np.ndarray     # (T,) uint64
    raw_values: np.ndarray    # (T, U) uint64 exact raw per-unit hardware counts (sum(axis=1) == block_sum)
    unit_domain: str = "other"
    per_sm_divisor: float = 1.0

    @property
    def values(self) -> np.ndarray:
        """Per-unit metric values in CUPTI metric units (scaled by `scale` e.g. 32 B/sector; exact uint64 if scale==1)."""
        if self.scale != 1.0 and np.isfinite(self.scale):
            return self.raw_values.astype(np.float64) * self.scale
        return self.raw_values

    @property
    def scaled(self) -> np.ndarray:
        """Per-unit values multiplied by the CUPTI metric scale as float64."""
        s = self.scale if np.isfinite(self.scale) else 1.0
        return self.raw_values.astype(np.float64) * s

    @property
    def exact(self) -> bool:
        return bool(np.all(self.raw_values.sum(axis=1) == self.block_sum))

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape

    @property
    def ndim(self) -> int:
        return self.values.ndim

    @property
    def size(self) -> int:
        return self.values.size

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, idx):
        return self.values[idx]

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        arr = self.values
        if dtype is not None:
            return np.asarray(arr, dtype=dtype)
        if copy:
            return arr.copy()
        return arr


def _coalesce_counters(raw_counters: list[UnitCounter]) -> list[UnitCounter]:
    """Coalesce compound hardware sub-counters sharing metric & unit layout, including
    additive groups (e.g. l1tex read = lsu + tex + tma) and linear differences
    (e.g. lts op_red = pos - __sub)."""
    groups: dict[tuple, list[tuple[int, UnitCounter]]] = {}
    order: list[tuple] = []
    for c in raw_counters:
        is_sub = c.metric.endswith("__sub") and "|" not in c.metric
        base_m = c.metric[:-5] if is_sub else c.metric
        key = (base_m, c.num_units, c.scale, c.valid_slots.tobytes())
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((-1 if is_sub else 1, c))
    out: list[UnitCounter] = []
    for key in order:
        base_m = key[0]
        grp = groups[key]
        if len(grp) == 1 and grp[0][0] == 1:
            out.append(grp[0][1])
            continue
        pos = [c for sgn, c in grp if sgn > 0]
        neg = [c for sgn, c in grp if sgn < 0]
        if not pos:
            out.extend(neg)
            continue
        m0 = pos[0]
        pos_rv = sum(c.raw_values for c in pos)
        pos_bs = sum(c.block_sum for c in pos)
        if not neg:
            out.append(UnitCounter(
                hash=0, metric=base_m, scale=m0.scale,
                num_units=m0.num_units, max_recs=m0.max_recs, valid_slots=m0.valid_slots,
                block_count=m0.block_count, block_sum=pos_bs, raw_values=pos_rv,
            ))
        else:
            neg_rv = sum(c.raw_values for c in neg)
            neg_bs = sum(c.block_sum for c in neg)
            diff_rv = np.where(pos_rv >= neg_rv, pos_rv - neg_rv, np.uint64(0))
            diff_bs = np.where(pos_bs >= neg_bs, pos_bs - neg_bs, np.uint64(0))
            out.append(UnitCounter(
                hash=0, metric=base_m, scale=m0.scale,
                num_units=m0.num_units, max_recs=m0.max_recs, valid_slots=m0.valid_slots,
                block_count=m0.block_count, block_sum=diff_bs, raw_values=diff_rv,
            ))
    return out


@dataclass
class UnitSeries:
    t_start_ns: np.ndarray    # (T,) int64
    t_end_ns: np.ndarray      # (T,) int64
    counters: list[UnitCounter]
    raw_counters: list[UnitCounter] | None = None
    range_idx: np.ndarray | None = None  # (T,) int64 launch/range index per segment

    def __post_init__(self) -> None:
        if self.range_idx is None:
            self.range_idx = np.zeros(len(self.t_start_ns), dtype=np.int64)
        sm_count = 0
        for c in self.counters:
            m = c.metric.lower()
            if ("l1tex__" in m or "sm__cycles_active" in m or "realtime" in m) and c.num_units > 0:
                sm_count = c.num_units
                break
        if sm_count == 0:
            for c in self.counters:
                if "sm__" in c.metric.lower() and c.max_recs in (128, 144, 160, 192):
                    sm_count = c.num_units
                    break
        for c in self.counters:
            c.unit_domain, c.per_sm_divisor = infer_unit_domain(c.metric, c.num_units, c.max_recs, c.scale, sm_count)

    def __len__(self) -> int:
        return len(self.counters)

    def __iter__(self):
        """Yield metric names (dict-like, so `[u[k] for k in u]` works cleanly)."""
        return (c.metric for c in self.counters)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return any(c.metric == key or key in c.metric.split("|") for c in self.counters)

    def keys(self) -> list[str]:
        return [c.metric for c in self.counters]

    def values(self) -> list[UnitCounter]:
        return list(self.counters)

    def items(self) -> list[tuple[str, UnitCounter]]:
        return [(c.metric, c) for c in self.counters]

    def by_metric(self, substr: str) -> list[UnitCounter]:
        return [c for c in self.counters if substr in c.metric]

    def __getitem__(self, key: int | str) -> UnitCounter:
        if isinstance(key, int):
            return self.counters[key]
        if not isinstance(key, str):
            raise TypeError(f"UnitSeries key must be str or int, got {type(key).__name__}")
        exact = [c for c in self.counters if c.metric == key or key in c.metric.split("|")]
        matches = exact if exact else self.by_metric(key)
        if not matches:
            raise KeyError(f"Counter {key!r} not found; available: {[c.metric for c in self.counters]}")
        if len(matches) == 1:
            return matches[0]
        if len({(c.num_units, c.scale, c.valid_slots.tobytes()) for c in matches}) == 1:
            m0 = matches[0]
            return UnitCounter(
                hash=0, metric=key, scale=m0.scale,
                num_units=m0.num_units, max_recs=m0.max_recs, valid_slots=m0.valid_slots,
                block_count=m0.block_count,
                block_sum=sum(c.block_sum for c in matches),
                raw_values=sum(c.raw_values for c in matches),
                unit_domain=m0.unit_domain, per_sm_divisor=m0.per_sm_divisor,
            )
        return matches[0]


def stack_unit_series(series_list: list[UnitSeries], range_ids: list[int]) -> UnitSeries:
    """Stack multiple per-launch UnitSeries along axis 0 (for multi-launch range/pm captures)."""
    if len(series_list) == 1:
        s0 = series_list[0]
        r0 = np.full(len(s0.t_start_ns), range_ids[0], dtype=np.int64)
        return UnitSeries(t_start_ns=s0.t_start_ns, t_end_ns=s0.t_end_ns,
                          counters=s0.counters, raw_counters=s0.raw_counters, range_idx=r0)

    # Cross-resolve any unnamed `hash_<64b>` raw counters (e.g. from a 0-block or empty range)
    # against exact 64-bit hardware counter hashes resolved in sibling ranges, then re-coalesce
    # so compound sub-counters (L1TEX read = lsu+tex+tma, LTS op_red = pos - __sub) align cleanly.
    known_by_hash: dict[int, tuple[str, float, np.ndarray, bool]] = {}
    for s in series_list:
        for c in (s.raw_counters if s.raw_counters is not None else s.counters):
            if c.hash and not c.metric.startswith("hash_"):
                has_data = bool(np.any(c.block_count > 0))
                prev = known_by_hash.get(c.hash)
                if prev is None or (not prev[3] and has_data):
                    known_by_hash[c.hash] = (c.metric, c.scale, c.valid_slots, has_data)

    if known_by_hash:
        resolved_list: list[UnitSeries] = []
        for s in series_list:
            if any(c.metric.startswith("hash_") for c in s.counters):
                src_raw = s.raw_counters if s.raw_counters is not None else s.counters
                fixed_raw: list[UnitCounter] = []
                changed = False
                for c in src_raw:
                    if c.metric.startswith("hash_") and c.hash in known_by_hash:
                        km, ks, kv, _ = known_by_hash[c.hash]
                        use_slots = kv if (len(kv) == len(c.valid_slots) and not np.any(c.block_count > 0)) else c.valid_slots
                        fixed_raw.append(UnitCounter(
                            hash=c.hash, metric=km, scale=ks,
                            num_units=c.num_units, max_recs=c.max_recs, valid_slots=use_slots,
                            block_count=c.block_count, block_sum=c.block_sum, raw_values=c.raw_values,
                        ))
                        changed = True
                    else:
                        fixed_raw.append(c)
                if changed:
                    resolved_list.append(UnitSeries(
                        t_start_ns=s.t_start_ns, t_end_ns=s.t_end_ns,
                        counters=_coalesce_counters(fixed_raw), raw_counters=fixed_raw,
                        range_idx=s.range_idx,
                    ))
                    continue
            resolved_list.append(s)
        series_list = resolved_list

    t_start = np.concatenate([s.t_start_ns for s in series_list])
    t_end = np.concatenate([s.t_end_ns for s in series_list])
    r_idx = np.concatenate([np.full(len(s.t_start_ns), rid, dtype=np.int64) for s, rid in zip(series_list, range_ids)])
    seg_lens = [len(s.t_start_ns) for s in series_list]

    order: list[str] = []
    rep: dict[str, UnitCounter] = {}
    for s in series_list:
        for c in s.counters:
            if c.metric not in rep:
                order.append(c.metric)
                rep[c.metric] = c

    stacked: list[UnitCounter] = []
    for m in order:
        r0 = rep[m]
        U = len(r0.valid_slots)
        bc_parts, bs_parts, rv_parts = [], [], []
        for s, nseg in zip(series_list, seg_lens):
            match = next((c for c in s.counters if c.metric == m and len(c.valid_slots) == U), None)
            if match is not None:
                bc_parts.append(match.block_count)
                bs_parts.append(match.block_sum)
                rv_parts.append(match.raw_values)
            else:
                bc_parts.append(np.zeros(nseg, dtype=np.uint64))
                bs_parts.append(np.zeros(nseg, dtype=np.uint64))
                rv_parts.append(np.zeros((nseg, U), dtype=np.uint64))
        stacked.append(UnitCounter(
            hash=r0.hash, metric=m, scale=r0.scale, num_units=r0.num_units,
            max_recs=r0.max_recs, valid_slots=r0.valid_slots,
            block_count=np.concatenate(bc_parts),
            block_sum=np.concatenate(bs_parts),
            raw_values=np.concatenate(rv_parts, axis=0),
        ))
    return UnitSeries(t_start_ns=t_start, t_end_ns=t_end, counters=stacked, range_idx=r_idx)


def decode_units_bin(path: str | Path) -> UnitSeries:
    """Load a compact ARGUS_U1 per-unit file written by libargus_pm.so."""
    buf = Path(path).read_bytes()
    if len(buf) < 16 or buf[:8] != b"ARGUSU1\x00":
        raise ValueError(f"Not an ARGUSU1 file: {path}")
    nseg, nc = struct.unpack_from("<II", buf, 8)
    off = 16
    metas = []
    for _ in range(nc):
        chash, num_units, max_recs, nvalid, mlen, scale = struct.unpack_from("<QHHHHd", buf, off)
        off += 24
        metric = buf[off : off + mlen].decode("utf-8", "replace")
        off += mlen
        valid_slots = np.frombuffer(buf, dtype=np.uint16, count=nvalid, offset=off).copy()
        off += nvalid * 2
        if not np.isfinite(scale):
            scale = 1.0
        metas.append((chash, metric, scale, num_units, max_recs, valid_slots))

    t_start = np.frombuffer(buf, dtype=np.int64, count=nseg, offset=off).copy()
    off += nseg * 8
    t_end = np.frombuffer(buf, dtype=np.int64, count=nseg, offset=off).copy()
    off += nseg * 8

    bcounts = [np.empty(nseg, dtype=np.uint64) for _ in range(nc)]
    bsums = [np.empty(nseg, dtype=np.uint64) for _ in range(nc)]
    vals = [np.empty((nseg, len(m[5])), dtype=np.uint64) for m in metas]

    for s in range(nseg):
        for ci, m in enumerate(metas):
            u = len(m[5])
            bc, bs = struct.unpack_from("<QQ", buf, off)
            off += 16
            bcounts[ci][s] = bc
            bsums[ci][s] = bs
            if u:
                vals[ci][s] = np.frombuffer(buf, dtype=np.uint64, count=u, offset=off)
                off += u * 8

    raw_counters = [
        UnitCounter(
            hash=m[0], metric=m[1] or f"hash_{m[0]:016x}", scale=m[2],
            num_units=m[3], max_recs=m[4], valid_slots=m[5],
            block_count=bcounts[ci], block_sum=bsums[ci], raw_values=vals[ci],
        )
        for ci, m in enumerate(metas)
    ]
    return UnitSeries(t_start_ns=t_start, t_end_ns=t_end, counters=_coalesce_counters(raw_counters), raw_counters=raw_counters)


def decode_lopdata_xor(init_path: str | Path, post_path: str | Path,
                       metric_names: list[str] | None = None) -> UnitSeries:
    """Decode raw CUPTI LOPDATA CounterDataImage pair (cdi_init.bin, cdi_post.bin) via XOR.

    Verified bit-exact on Blackwell B200 (sm_100) for both Range Profiler and PM Sampling.
    """
    a = np.fromfile(init_path, dtype=np.uint8)
    b = np.fromfile(post_path, dtype=np.uint8)
    if len(a) != len(b) or bytes(b[:7]) != b"LOPDATA":
        raise ValueError("Expected equal-sized LOPDATA init and post CounterDataImage files")
    x = np.bitwise_xor(a, b)

    off_ct = struct.unpack_from("<I", b, 32)[0]
    off_si = struct.unpack_from("<I", b, 56)[0]
    n_counters = struct.unpack_from("<I", b, off_ct + 24)[0]
    seg_base, seg_stride, _max_segs, num_segs = struct.unpack_from("<4Q", b, off_si + 8)
    seg_hdr_sz = struct.unpack_from("<I", b, off_si + 44)[0]

    defs = []
    for i in range(n_counters):
        o = off_ct + 40 + i * 24
        chash, rec_off, max_recs, num_units, _, _ = struct.unpack_from("<QIHHII", b, o)
        defs.append((chash, rec_off, max_recs, num_units))

    T = int(num_segs)
    t_start = np.zeros(T, dtype=np.int64)
    t_end = np.zeros(T, dtype=np.int64)
    raw_counters: list[UnitCounter] = []

    for ci, (chash, rec_off, max_recs, num_units) in enumerate(defs):
        # Discover physical valid slots from segment 0
        if T > 0:
            b0 = int(seg_base + seg_hdr_sz + rec_off * 32)
            u0 = np.frombuffer(x[b0 + 32 : b0 + 32 + max_recs * 32], dtype=np.uint64).reshape(max_recs, 4)
            vslots = np.flatnonzero(u0[:, 0] != 0).astype(np.uint16)
            if len(vslots) == 0:
                vslots = np.arange(num_units, dtype=np.uint16)
        else:
            vslots = np.arange(num_units, dtype=np.uint16)

        bc = np.empty(T, dtype=np.uint64)
        bs = np.empty(T, dtype=np.uint64)
        uv = np.empty((T, len(vslots)), dtype=np.uint64)
        for s in range(T):
            b0 = int(seg_base + s * seg_stride + seg_hdr_sz + rec_off * 32)
            bc[s], bs[s] = struct.unpack_from("<QQ", x, b0)
            u = np.frombuffer(x[b0 + 32 : b0 + 32 + max_recs * 32], dtype=np.uint64).reshape(max_recs, 4)
            uv[s] = u[vslots, 1]

        mname = metric_names[ci] if (metric_names and ci < len(metric_names)) else f"hash_{chash:016x}"
        raw_counters.append(UnitCounter(
            hash=chash, metric=mname, scale=1.0,
            num_units=num_units, max_recs=max_recs, valid_slots=vslots,
            block_count=bc, block_sum=bs, raw_values=uv,
        ))
    return UnitSeries(t_start_ns=t_start, t_end_ns=t_end, counters=_coalesce_counters(raw_counters), raw_counters=raw_counters)
