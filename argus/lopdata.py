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
    values: np.ndarray        # (T, U) uint64 exact raw per-unit values (sum(axis=1) == block_sum)

    @property
    def scaled(self) -> np.ndarray:
        """Per-unit values multiplied by the CUPTI metric scale (e.g. 32 B/sector)."""
        return self.values.astype(np.float64) * self.scale

    @property
    def exact(self) -> bool:
        return bool(np.all(self.values.sum(axis=1) == self.block_sum))


@dataclass
class UnitSeries:
    t_start_ns: np.ndarray    # (T,) int64
    t_end_ns: np.ndarray      # (T,) int64
    counters: list[UnitCounter]

    def by_metric(self, substr: str) -> list[UnitCounter]:
        return [c for c in self.counters if substr in c.metric]

    def __getitem__(self, key: int | str) -> UnitCounter:
        if isinstance(key, int):
            return self.counters[key]
        exact = [c for c in self.counters if c.metric == key or key in c.metric.split("|")]
        matches = exact if exact else self.by_metric(key)
        if not matches:
            raise KeyError(f"Counter {key!r} not found; available: {[c.metric for c in self.counters]}")
        if len(matches) == 1:
            return matches[0]
        # Composite metric (e.g. l1tex__m_xbar2l1tex_read_bytes = lsu + tex + tma raw counters):
        # sum element-wise when all contributing raw counters share the same physical unit array.
        if len({(c.num_units, c.scale, c.valid_slots.tobytes()) for c in matches}) == 1:
            m0 = matches[0]
            return UnitCounter(
                hash=0, metric=key, scale=m0.scale,
                num_units=m0.num_units, max_recs=m0.max_recs, valid_slots=m0.valid_slots,
                block_count=m0.block_count,
                block_sum=sum(c.block_sum for c in matches),
                values=sum(c.values for c in matches),
            )
        return matches[0]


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

    counters = [
        UnitCounter(
            hash=m[0], metric=m[1] or f"hash_{m[0]:016x}", scale=m[2],
            num_units=m[3], max_recs=m[4], valid_slots=m[5],
            block_count=bcounts[ci], block_sum=bsums[ci], values=vals[ci],
        )
        for ci, m in enumerate(metas)
    ]
    return UnitSeries(t_start_ns=t_start, t_end_ns=t_end, counters=counters)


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
    counters: list[UnitCounter] = []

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
        counters.append(UnitCounter(
            hash=chash, metric=mname, scale=1.0,
            num_units=num_units, max_recs=max_recs, valid_slots=vslots,
            block_count=bc, block_sum=bs, values=uv,
        ))
    return UnitSeries(t_start_ns=t_start, t_end_ns=t_end, counters=counters)
