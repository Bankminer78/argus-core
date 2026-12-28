"""Raw 32-byte NVIDIA PMA PC-sampling packet decoder for Hopper (sm_90) & Blackwell (sm_100/120).

Preserves the exact joint hardware observation:
  (sm_id, unit, gpc, tpc, seq, pkt_idx, pc, pc_offset, warp, smsp, stall_key, not_issued)
and exposes untouched raw packets as (N, 32) uint8.
"""
from __future__ import annotations
import collections
import csv
from pathlib import Path
import numpy as np

SM90_KEYMAP: dict[int, str] = {
    1: "drain", 2: "imc_miss", 3: "barrier", 4: "membar", 5: "sleeping",
    7: "branch_resolving", 8: "wait", 10: "long_scoreboard", 11: "short_scoreboard",
    12: "no_instructions", 13: "math_pipe_throttle", 16: "lg_throttle",
    17: "mio_throttle", 18: "dispatch_stall", 19: "selected",
    20: "not_selected", 21: "misc",
}
SM100_KEYMAP: dict[int, str] = {
    1: "drain", 2: "barrier", 3: "membar", 4: "sleeping", 5: "branch_resolving",
    6: "wait", 8: "long_scoreboard", 9: "short_scoreboard", 10: "no_instructions",
    11: "math_pipe_throttle", 12: "tex_throttle", 14: "lg_throttle",
    15: "mio_throttle", 16: "dispatch_stall", 17: "selected",
    18: "not_selected", 19: "misc",
}
KEYMAPS = {"sm_90": SM90_KEYMAP, "sm_100": SM100_KEYMAP, "sm_120": SM100_KEYMAP}

PC_DTYPE = np.dtype([
    ("sm_id", np.int16),
    ("unit", np.uint16),
    ("gpc", np.int16),
    ("tpc", np.int16),
    ("seq", np.int32),
    ("pkt_idx", np.int32),
    ("pc", np.uint64),
    ("pc_offset", np.int64),
    ("warp", np.uint8),
    ("smsp", np.int8),
    ("stall_key", np.uint8),
    ("not_issued", np.uint8),
])


def raw_pma_packets(path: str | Path) -> np.ndarray:
    """Return untouched 32-byte PMA packets as an (N, 32) uint8 array."""
    raw = np.fromfile(path, dtype=np.uint8)
    n = (len(raw) // 32) * 32
    return raw[:n].reshape(-1, 32)


def infer_topology(units: np.ndarray) -> dict:
    """Infer exact physical GPC/TPC floorsweep from observed PMA SM unit IDs."""
    uniq = sorted(int(u) for u in np.unique(units))
    if not uniq:
        return {"num_sms": 0, "num_gpcs": 0, "sms_per_gpc": [], "unit_to_sm": {}, "unit_to_gpc_tpc": {}}
    # Group unit IDs into GPCs by detecting inter-GPC gaps (> 4 between consecutive SM unit IDs)
    gpcs: list[list[int]] = [[uniq[0]]]
    for u in uniq[1:]:
        if u - gpcs[-1][-1] > 4:
            gpcs.append([u])
        else:
            gpcs[-1].append(u)
    unit_to_sm = {u: i for i, u in enumerate(uniq)}
    unit_to_gt: dict[int, tuple[int, int]] = {}
    for g, grp in enumerate(gpcs):
        base = grp[0]
        for u in grp:
            unit_to_gt[u] = (g, (u - base) // 2)
    return {
        "num_sms": len(uniq),
        "num_gpcs": len(gpcs),
        "sms_per_gpc": [len(g) for g in gpcs],
        "unit_min": uniq[0],
        "unit_max": uniq[-1],
        "unit_to_sm": unit_to_sm,
        "unit_to_gpc_tpc": unit_to_gt,
    }


def _extract_9b_records(pkts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reassemble 9-byte records per physical SM unit, resyncing on ALIGN headers."""
    hdr = pkts[:, 4:8].copy().view(np.uint32).ravel()
    nbytes = (hdr & 0x1F).astype(np.int32)
    units = (((hdr >> 8) & 0xFF) | (((hdr >> 25) & 0x7) << 8)).astype(np.uint16)
    align = ((hdr >> 28) & 1).astype(np.uint8)
    valid = (nbytes > 0) & (nbytes <= 28)
    idxs = np.flatnonzero(valid)

    # Concatenate payload bytes per unit, preserving packet indices and per-SM sequence order
    by_unit: dict[int, list[tuple[int, int, bytes]]] = collections.defaultdict(list)
    for pi in idxs:
        nb = int(nbytes[pi])
        u = int(units[pi])
        p = pkts[pi]
        pay = bytes(p[0:4]) + bytes(p[8:32])
        by_unit[u].append((int(pi), int(align[pi]), pay[:nb]))

    rec_chunks: list[np.ndarray] = []
    unit_chunks: list[np.ndarray] = []
    seq_chunks: list[np.ndarray] = []
    pkt_chunks: list[np.ndarray] = []

    for u, items in sorted(by_unit.items()):
        buf = bytearray()
        pkt_of_byte: list[int] = []
        unit_recs = bytearray()
        unit_pkts: list[int] = []
        for pi, al, pay in items:
            if al and (len(buf) % 9) != 0:
                buf.clear()
                pkt_of_byte.clear()
            buf.extend(pay)
            pkt_of_byte.extend([pi] * len(pay))
            n_full = len(buf) // 9
            if n_full:
                take = n_full * 9
                unit_recs.extend(buf[:take])
                for r in range(n_full):
                    unit_pkts.append(pkt_of_byte[r * 9])
                del buf[:take]
                del pkt_of_byte[:take]
        n = len(unit_pkts)
        if n:
            rec_chunks.append(np.frombuffer(unit_recs, dtype=np.uint8).reshape(n, 9))
            unit_chunks.append(np.full(n, u, dtype=np.uint16))
            seq_chunks.append(np.arange(n, dtype=np.int32))
            pkt_chunks.append(np.asarray(unit_pkts, dtype=np.int32))

    if not rec_chunks:
        return (np.empty((0, 9), np.uint8), np.empty(0, np.uint16),
                np.empty(0, np.int32), np.empty(0, np.int32))
    return (np.vstack(rec_chunks), np.concatenate(unit_chunks),
            np.concatenate(seq_chunks), np.concatenate(pkt_chunks))


def _load_cupti_pc_offsets(csv_path: str | Path) -> dict[int, int]:
    """Return {pc_offset: total_samples} from CUPTI's pc_r*.csv."""
    counts: dict[int, int] = collections.Counter()
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            counts[int(row["pc_offset"])] += int(row["samples"])
    return dict(counts)


def _calibrate_pc_base(pcs: np.ndarray, cupti_counts: dict[int, int]) -> int:
    """Find exact virtual-address base so (pc - base) matches CUPTI's pc_offset distribution."""
    if len(pcs) == 0 or not cupti_counts:
        return int(pcs.min()) if len(pcs) else 0
    raw_top = collections.Counter(pcs.tolist()).most_common(8)
    cup_top = sorted(cupti_counts.items(), key=lambda kv: -kv[1])[:8]
    cup_set = set(cupti_counts.keys())
    best_base, best_hits = int(pcs.min()), -1
    uniq_pcs = np.unique(pcs)
    for r_pc, _ in raw_top:
        for c_off, _ in cup_top:
            base = r_pc - c_off
            if base < 0:
                continue
            hits = sum(1 for p in uniq_pcs if (int(p) - base) in cup_set)
            if hits > best_hits:
                best_hits, best_base = hits, base
    return best_base


def decode_pma(pma_path: str | Path, arch: str = "auto",
               cupti_csv: str | Path | None = None) -> tuple[np.ndarray, dict, dict[int, str]]:
    """Decode raw PMA packets into a structured PC_DTYPE array, topology dict, and stall keymap.

    arch: "sm_90", "sm_100", "sm_120", or "auto" (distinguishes sm_120 vs sm_90/100 from b8 bits).
    """
    pkts = raw_pma_packets(pma_path)
    recs, units, seqs, pkt_idxs = _extract_9b_records(pkts)
    topo = infer_topology(units)
    n = len(recs)
    if n == 0:
        return np.empty(0, dtype=PC_DTYPE), topo, KEYMAPS.get(arch, SM100_KEYMAP)

    lo = recs[:, :8].copy().view(np.uint64).ravel()
    b8 = recs[:, 8]

    if arch == "auto":
        # On sm_90 / sm_100, b8 is 0x3f or 0x7f (low 6 bits all 1s); on sm_120, b8[7:4]=warp_in_smsp, b8[3]=not_issued.
        frac_3f7f = float(np.mean((b8 & 0x3F) == 0x3F))
        arch = "sm_100" if frac_3f7f > 0.8 else "sm_120"

    if arch == "sm_120":
        stall = (lo & 0x3F).astype(np.uint8)
        smsp = ((lo >> 6) & 0x3).astype(np.int8)
        pc = ((lo >> 8) & ((1 << 53) - 1)) * 16
        not_issued = ((b8 >> 3) & 1).astype(np.uint8)
        warp = (smsp.astype(np.uint8) * 12 + ((b8 >> 4) & 0xF)).astype(np.uint8)
    else:  # sm_90 (Hopper) & sm_100 (Blackwell B200/GB200)
        pc = (lo & ((1 << 53) - 1)) * 16
        stall = ((lo >> 53) & 0x1F).astype(np.uint8)
        warp = ((lo >> 58) & 0x3F).astype(np.uint8)
        smsp = np.full(n, -1, dtype=np.int8)
        not_issued = ((b8 >> 6) & 1).astype(np.uint8)

    base = _calibrate_pc_base(pc, _load_cupti_pc_offsets(cupti_csv)) if cupti_csv and Path(cupti_csv).exists() else int(pc.min())

    out = np.empty(n, dtype=PC_DTYPE)
    u2sm = topo["unit_to_sm"]
    u2gt = topo["unit_to_gpc_tpc"]
    out["sm_id"] = [u2sm[int(u)] for u in units]
    out["unit"] = units
    out["gpc"] = [u2gt[int(u)][0] for u in units]
    out["tpc"] = [u2gt[int(u)][1] for u in units]
    out["seq"] = seqs
    out["pkt_idx"] = pkt_idxs
    out["pc"] = pc
    out["pc_offset"] = pc.astype(np.int64) - int(base)
    out["warp"] = warp
    out["smsp"] = smsp
    out["stall_key"] = stall
    out["not_issued"] = not_issued
    return out, topo, KEYMAPS.get(arch, SM100_KEYMAP)
