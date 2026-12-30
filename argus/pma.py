"""Raw 32-byte NVIDIA PMA PC-sampling packet decoder for Hopper (sm_90) & Blackwell (sm_100/120).

Preserves the exact joint hardware observation:
  (sm_id, unit, gpc, tpc, seq, pkt_idx, pc, pc_offset, warp, smsp, stall_key, not_issued)
and exposes untouched raw packets as (N, 32) uint8.
"""
from __future__ import annotations
import collections
import csv
import ctypes
import re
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
    ("slot", np.int16),
    ("die", np.int8),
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
    ("func_id", np.int32),
])

PC_AGG_DTYPE = np.dtype([
    ("sm_id", np.int16),
    ("slot", np.int16),
    ("die", np.int8),
    ("unit", np.uint16),
    ("gpc", np.int16),
    ("tpc", np.int16),
    ("pc", np.uint64),
    ("pc_offset", np.int64),
    ("warp", np.uint8),
    ("smsp", np.int8),
    ("stall_key", np.uint8),
    ("not_issued", np.uint8),
    ("samples", np.uint64),
    ("func_id", np.int32),
])

_MARK_SLICE_RE = re.compile(r"^MARK\s+(start|stop)\s+range=(\d+)\b.*\bdumped=(\d+)\b")


def parse_pma_range_slices(ioctl_log_path: str | Path, pma_size: int) -> list[tuple[int, int, int]]:
    """Parse per-range PMA byte slices `[(range_idx, b_start, b_end), ...]` from `*_ioctl.log`.

    `argus_pc.cpp` + `argus_tap.c` bracket every sampled launch with `MARK start range=R ... dumped=B0`
    and `MARK stop range=R ... dumped=B1` (with `tap_on` gated strictly inside `[start, stop)`), so each
    32-byte-aligned `[B0, B1)` span contains exclusively range `R`'s PMA hardware packets.
    """
    p = Path(ioctl_log_path)
    if not p.exists() or pma_size < 32:
        return []
    slices: list[tuple[int, int, int]] = []
    cur_range: int | None = None
    cur_start = 0
    proc_base = 0
    last_dumped = 0
    seen_tap = False
    try:
        text = p.read_text(errors="replace")
    except OSError:
        return []
    for line in text.splitlines():
        if line.startswith("TAP start "):
            if seen_tap:
                proc_base += last_dumped
                last_dumped = 0
                cur_range = None
            seen_tap = True
            continue
        if line.startswith("END dumped="):
            try:
                last_dumped = max(last_dumped, int(line.split("=", 1)[1].strip()))
            except ValueError:
                pass
            cur_range = None
            continue
        m = _MARK_SLICE_RE.match(line)
        if not m:
            continue
        kind = m.group(1)
        rid = int(m.group(2))
        dumped = int(m.group(3))
        if dumped > last_dumped:
            last_dumped = dumped
        abs_off = proc_base + dumped
        if kind == "start":
            cur_range = rid
            cur_start = abs_off
        elif kind == "stop":
            if cur_range == rid and abs_off > cur_start:
                s0 = (min(cur_start, pma_size) // 32) * 32
                s1 = (min(abs_off, pma_size) // 32) * 32
                if s1 > s0:
                    slices.append((rid, s0, s1))
            cur_range = None
    return slices

# Verified architectural PMA SM unit layouts:
#   gpc = (unit - base) // stride
#   loc = (unit - base) % stride   (0 .. 2*tpcs_per_gpc - 1)
#   tpc = loc % tpcs_per_gpc, sm_in_tpc = loc // tpcs_per_gpc
#   slot = gpc * (2 * tpcs_per_gpc) + tpc * 2 + sm_in_tpc   (matches LOPDATA valid_slots 1:1!)
ARCH_TOPO: dict[str, dict[str, int]] = {
    "sm_100": {"base": 1064, "stride": 46, "tpcs_per_gpc": 10, "max_gpcs": 8,  "dies": 2},
    "sm_90":  {"base": 1029, "stride": 64, "tpcs_per_gpc": 9,  "max_gpcs": 8,  "dies": 1},
    "sm_120": {"base": 1012, "stride": 29, "tpcs_per_gpc": 8,  "max_gpcs": 12, "dies": 1},
}


def raw_pma_packets(path: str | Path) -> np.ndarray:
    """Return untouched 32-byte PMA packets as an (N, 32) uint8 array."""
    raw = np.fromfile(path, dtype=np.uint8)
    n = (len(raw) // 32) * 32
    return raw[:n].reshape(-1, 32)


def _match_arch_topo(uniq: list[int], arch: str = "auto") -> tuple[str, dict[str, int]] | None:
    order = [arch] if arch in ARCH_TOPO else ["sm_100", "sm_90", "sm_120"]
    for name in order:
        spec = ARCH_TOPO[name]
        base, stride = spec["base"], spec["stride"]
        max_loc = 2 * spec["tpcs_per_gpc"]
        max_gpcs = spec["max_gpcs"]
        if all(u >= base and 0 <= (u - base) // stride < max_gpcs and (u - base) % stride < max_loc for u in uniq):
            return name, spec
    return None


def infer_topology(units: np.ndarray, arch: str = "auto") -> dict:
    """Infer exact physical GPC/TPC/slot/die topology from observed PMA SM unit IDs.

    Maps each PMA unit to its invariant architectural SM slot (`slot == LOPDATA units.slot`)
    regardless of grid size or cluster launch count, preventing SM renumbering or synthetic GPC splits.
    """
    uniq = sorted(int(u) for u in np.unique(units))
    if not uniq:
        return {
            "num_sms": 0, "num_gpcs": 0, "dies": 1, "sms_per_gpc": [],
            "unit_to_sm": {}, "unit_to_slot": {}, "unit_to_die": {}, "unit_to_gpc_tpc": {},
        }

    matched = _match_arch_topo(uniq, arch=arch)
    if matched is not None:
        arch_name, spec = matched
        base, stride = spec["base"], spec["stride"]
        tpcs = spec["tpcs_per_gpc"]
        max_gpcs = spec["max_gpcs"]
        dies = spec["dies"]
        slots_per_gpc = 2 * tpcs
        sms_per_gpc = [0] * max_gpcs
        unit_to_slot: dict[int, int] = {}
        unit_to_die: dict[int, int] = {}
        unit_to_gt: dict[int, tuple[int, int]] = {}
        for u in uniq:
            g = (u - base) // stride
            loc = (u - base) % stride
            tpc = loc % tpcs
            sm_in_tpc = loc // tpcs
            slot = g * slots_per_gpc + tpc * 2 + sm_in_tpc
            die = 1 if (dies == 2 and g >= max_gpcs // 2) else 0
            sms_per_gpc[g] += 1
            unit_to_slot[u] = slot
            unit_to_die[u] = die
            unit_to_gt[u] = (g, tpc)
        # Keep sm_id ordered by architectural slot so dense indexing is deterministic
        by_slot = sorted(uniq, key=lambda u: unit_to_slot[u])
        unit_to_sm = {u: i for i, u in enumerate(by_slot)}
        return {
            "arch": arch_name,
            "num_sms": len(uniq),
            "num_gpcs": max_gpcs,
            "active_gpcs": sum(1 for c in sms_per_gpc if c > 0),
            "dies": dies,
            "slots_per_gpc": slots_per_gpc,
            "sms_per_gpc": sms_per_gpc,
            "unit_min": uniq[0],
            "unit_max": uniq[-1],
            "unit_to_sm": unit_to_sm,
            "unit_to_slot": unit_to_slot,
            "unit_to_die": unit_to_die,
            "unit_to_gpc_tpc": unit_to_gt,
        }

    # Generic fallback for synthetic / unknown architectures: group unit IDs by inter-GPC gap (> 4)
    gpcs: list[list[int]] = [[uniq[0]]]
    for u in uniq[1:]:
        if u - gpcs[-1][-1] > 4:
            gpcs.append([u])
        else:
            gpcs[-1].append(u)
    unit_to_sm = {u: i for i, u in enumerate(uniq)}
    unit_to_slot = dict(unit_to_sm)
    unit_to_die = {u: 0 for u in uniq}
    unit_to_gt = {}
    for g, grp in enumerate(gpcs):
        base = grp[0]
        for u in grp:
            unit_to_gt[u] = (g, (u - base) // 2)
    return {
        "arch": arch,
        "num_sms": len(uniq),
        "num_gpcs": len(gpcs),
        "active_gpcs": len(gpcs),
        "dies": 1,
        "sms_per_gpc": [len(g) for g in gpcs],
        "unit_min": uniq[0],
        "unit_max": uniq[-1],
        "unit_to_sm": unit_to_sm,
        "unit_to_slot": unit_to_slot,
        "unit_to_die": unit_to_die,
        "unit_to_gpc_tpc": unit_to_gt,
    }


def _extract_9b_records(pkts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reassemble 9-byte records per physical SM unit, resyncing on ALIGN headers (vectorized)."""
    hdr = pkts[:, 4:8].copy().view(np.uint32).ravel()
    nbytes = (hdr & 0x1F).astype(np.int32)
    units = (((hdr >> 8) & 0xFF) | (((hdr >> 25) & 0x7) << 8)).astype(np.uint16)
    align = ((hdr >> 28) & 1).astype(np.uint8)
    valid = (nbytes > 0) & (nbytes <= 28)
    idxs = np.flatnonzero(valid)
    if len(idxs) == 0:
        return (np.empty((0, 9), np.uint8), np.empty(0, np.uint16),
                np.empty(0, np.int32), np.empty(0, np.int32))

    v_pkts = pkts[idxs]
    v_nb = nbytes[idxs]
    v_u = units[idxs]
    v_al = align[idxs]
    v_pay = np.empty((len(idxs), 28), dtype=np.uint8)
    v_pay[:, :4] = v_pkts[:, :4]
    v_pay[:, 4:] = v_pkts[:, 8:32]

    order = np.argsort(v_u, kind="stable")
    s_u = v_u[order]
    s_nb = v_nb[order]
    s_al = v_al[order]
    s_pi = idxs[order].astype(np.int32)
    s_pay = v_pay[order]

    splits = np.flatnonzero(np.diff(s_u)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(s_u)]))

    col_idx = np.arange(28, dtype=np.int32)[None, :]
    rec_chunks: list[np.ndarray] = []
    unit_chunks: list[np.ndarray] = []
    seq_chunks: list[np.ndarray] = []
    pkt_chunks: list[np.ndarray] = []

    for st, en in zip(starts.tolist(), ends.tolist()):
        u = int(s_u[st])
        u_nb = s_nb[st:en]
        u_al = s_al[st:en]
        u_pi = s_pi[st:en]
        u_pay = s_pay[st:en]

        cum = np.cumsum(u_nb, dtype=np.int64)
        prev_rem = (cum - u_nb) % 9
        if not np.any((u_al == 1) & (prev_rem != 0)):
            if bool(np.all(u_nb == 27)):
                n = len(u_nb) * 3
                recs = u_pay[:, :27].reshape(n, 9)
                upkt = np.repeat(u_pi, 3)
            else:
                flat = u_pay[col_idx < u_nb[:, None]]
                n = len(flat) // 9
                if n == 0:
                    continue
                recs = flat[: n * 9].reshape(n, 9)
                upkt = u_pi[np.searchsorted(cum, np.arange(n, dtype=np.int64) * 9, side="right")]
            rec_chunks.append(recs)
            unit_chunks.append(np.full(n, u, dtype=np.uint16))
            seq_chunks.append(np.arange(n, dtype=np.int32))
            pkt_chunks.append(upkt.astype(np.int32, copy=False))
        else:
            buf = bytearray()
            pkt_of_byte: list[int] = []
            unit_recs = bytearray()
            unit_pkts: list[int] = []
            for j in range(len(u_nb)):
                nb = int(u_nb[j])
                pi = int(u_pi[j])
                if int(u_al[j]) and (len(buf) % 9) != 0:
                    buf.clear()
                    pkt_of_byte.clear()
                buf.extend(u_pay[j, :nb].tobytes())
                pkt_of_byte.extend([pi] * nb)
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


_SASS_ANCHOR_PREFIXES: dict[str, tuple[str, ...]] = {
    "barrier": ("BAR", "BSYNC", "WARPSYNC", "SYNCS", "UCGABAR", "CGA_BAR", "DEPBAR", "MBAR"),
    "sleeping": ("NANOSLEEP",),
    "membar": ("MEMBAR", "FENCE", "ERRBAR", "CCTL"),
}


def _build_sass_stall_anchors(sass_rows: list[dict] | None) -> dict[str, set[int]]:
    """Map hardware PMA stall reasons to SASS pc_offsets that trigger them.

    On Hopper (sm_90) and Blackwell (sm_100/120), BAR.SYNC.DEFER_BLOCKING, NANOSLEEP, and MEMBAR
    advance the warp PC so the stall sample is attributed to `pc_offset + 0x10` (or `pc_offset`
    for blocking barriers/SYNCS), giving a unique structural fingerprint for pc_base calibration.
    """
    anchors: dict[str, set[int]] = {k: set() for k in _SASS_ANCHOR_PREFIXES}
    if not sass_rows:
        return anchors
    for r in sass_rows:
        op = str(r.get("op", "")).upper()
        off = int(r["pc_offset"])
        for stall_name, prefixes in _SASS_ANCHOR_PREFIXES.items():
            if any(op.startswith(px) for px in prefixes):
                anchors[stall_name].add(off)
                anchors[stall_name].add(off + 0x10)
    return anchors


def _load_cupti_pc_data(
    csv_paths: str | Path | list[Path] | tuple[Path, ...] | None,
    kernel: str = "",
) -> tuple[dict[int, int], dict[tuple[int, str], int]]:
    """Return ({pc_offset: samples}, {(pc_offset, reason): samples}) across all CUPTI pc_r*.csv files."""
    if not csv_paths:
        return {}, {}
    paths = [Path(csv_paths)] if isinstance(csv_paths, (str, Path)) else [Path(p) for p in csv_paths]
    all_pc: dict[int, int] = collections.Counter()
    filt_pc: dict[int, int] = collections.Counter()
    all_st: dict[tuple[int, str], int] = collections.Counter()
    filt_st: dict[tuple[int, str], int] = collections.Counter()
    for p in paths:
        if not p.exists():
            continue
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                off = int(row["pc_offset"])
                samp = int(row["samples"])
                reason = (row.get("reason") or "").strip()
                all_pc[off] += samp
                if reason:
                    all_st[(off, reason)] += samp
                if kernel and kernel in (row.get("func") or ""):
                    filt_pc[off] += samp
                    if reason:
                        filt_st[(off, reason)] += samp
    if filt_pc:
        return dict(filt_pc), dict(filt_st)
    return dict(all_pc), dict(all_st)


def _load_cupti_pc_offsets(csv_path: str | Path, kernel: str = "") -> dict[int, int]:
    """Return {pc_offset: total_samples} from CUPTI's pc_r*.csv (filtered to `kernel` when matched)."""
    pc_counts, _ = _load_cupti_pc_data(csv_path, kernel=kernel)
    return pc_counts


def _calibrate_pc_base(
    pcs: np.ndarray,
    cupti_counts: dict[int, int],
    sass_offsets: set[int] | None = None,
    *,
    stalls: np.ndarray | None = None,
    keymap: dict[int, str] | None = None,
    cupti_stalls: dict[tuple[int, str], int] | None = None,
    sass_rows: list[dict] | None = None,
    weights: np.ndarray | None = None,
) -> int:
    """Find exact virtual-address base so (pc - base) matches CUPTI's pc_offset & SASS structure.

    Handles:
    - Stripped / hand-assembled cubins where CUPTI CSV is empty or truncated (Issue #7).
    - Preceding helper-kernel tail packets loaded below --kernel (Issue #19).
    - Persistent warp-specialized cubins where the pc=0x0000 prologue was never sampled (Issue #25),
      by sweeping 16 B-aligned prologue shifts and correlating PMA barrier/sleeping/membar stalls
      against SASS BAR/SYNCS/UCGABAR/NANOSLEEP/MEMBAR opcodes and CUPTI (pc_offset, stall) counts.
    """
    if len(pcs) == 0:
        return 0
    if sass_offsets is None and sass_rows:
        sass_offsets = {int(r["pc_offset"]) for r in sass_rows}

    if weights is None:
        uniq_pcs, counts = np.unique(pcs, return_counts=True)
        total_samples = int(len(pcs))
    else:
        w = np.asarray(weights, dtype=np.int64)
        uniq_pcs, inv = np.unique(pcs, return_inverse=True)
        counts = np.zeros(len(uniq_pcs), dtype=np.int64)
        np.add.at(counts, inv, w)
        total_samples = int(w.sum())
    pc_min = int(uniq_pcs[0])
    uniq_list = uniq_pcs.tolist()
    cnt_list = counts.tolist()

    # Build per-(pc, stall_name) PMA counts when stalls + keymap are available
    pma_stall_cnt: dict[tuple[int, str], int] = {}
    anchor_pma: dict[str, list[tuple[int, int]]] = {k: [] for k in _SASS_ANCHOR_PREFIXES}
    anchor_tot = 0
    if stalls is not None and keymap is not None and len(stalls) == len(pcs):
        keys = (pcs.astype(np.uint64) << np.uint64(8)) | stalls.astype(np.uint64)
        if weights is None:
            u_keys, u_cnts = np.unique(keys, return_counts=True)
        else:
            u_keys, inv_k = np.unique(keys, return_inverse=True)
            u_cnts = np.zeros(len(u_keys), dtype=np.int64)
            np.add.at(u_cnts, inv_k, np.asarray(weights, dtype=np.int64))
        u_p = (u_keys >> np.uint64(8)).tolist()
        u_s = (u_keys & np.uint64(0xFF)).tolist()
        u_c = u_cnts.tolist()
        for p, sk, c in zip(u_p, u_s, u_c):
            sname = keymap.get(sk, "")
            if sname:
                pma_stall_cnt[(p, sname)] = c
                if sname in anchor_pma:
                    anchor_pma[sname].append((p, c))
                    anchor_tot += c
        for sname in anchor_pma:
            anchor_pma[sname].sort(key=lambda kv: -kv[1])

    sass_anchors = _build_sass_stall_anchors(sass_rows)
    has_sass_anchors = anchor_tot > 0 and any(bool(sass_anchors[k]) and bool(anchor_pma[k]) for k in _SASS_ANCHOR_PREFIXES)

    # Identify code-cluster starts (jumps >= 64 B or 128 B-aligned PCs)
    cluster_starts: list[int] = [pc_min]
    if len(uniq_pcs) > 1:
        gaps = np.flatnonzero(np.diff(uniq_pcs) >= 64) + 1
        cluster_starts.extend(int(uniq_pcs[i]) for i in gaps[:32])
    aligned_pcs = [int(p) for p in uniq_pcs if (int(p) & 0x7F) == 0][:32]

    max_sass = max(sass_offsets) if sass_offsets else -1
    cup_max = max(cupti_counts.keys()) if cupti_counts else -1
    cupti_truncated = bool(cupti_counts and sass_offsets and max_sass > 0 and cup_max < 0.5 * max_sass)

    cand_bases: list[int] = []
    seen_cands: set[int] = set()

    def _add_cand(b: int) -> None:
        if b >= 0 and b not in seen_cands:
            seen_cands.add(b)
            cand_bases.append(b)

    # 1. CUPTI (raw_pc - cupti_offset) pairs
    if cupti_counts:
        top_idx = np.argsort(counts)[::-1][:12]
        early_n = 64 if cupti_truncated else 8
        raw_cands = list(dict.fromkeys(
            [int(uniq_pcs[i]) for i in top_idx]
            + [int(p) for p in uniq_pcs[:early_n]]
            + cluster_starts[:8]
            + aligned_pcs[:8]
        ))
        cup_cands = list(dict.fromkeys(
            [c for c, _ in sorted(cupti_counts.items(), key=lambda kv: -kv[1])[:12]]
            + sorted(cupti_counts.keys())[: (24 if cupti_truncated else 8)]
        ))
        for r_pc in raw_cands:
            for c_off in cup_cands:
                _add_cand(r_pc - c_off)

    # 2. Direct SASS stall-anchor pairing (locks exact base even for arbitrarily long unsampled prologues)
    if has_sass_anchors:
        for sname in _SASS_ANCHOR_PREFIXES:
            a_offs = sorted(sass_anchors[sname])
            if not a_offs or not anchor_pma[sname]:
                continue
            max_pma_a = 4 if len(a_offs) <= 128 else 2
            for r_pc, _ in anchor_pma[sname][:max_pma_a]:
                for a_off in a_offs[:512]:
                    _add_cand(r_pc - a_off)

    # 3. 16 B-aligned prologue-skip sweep below cluster_starts when SASS stall anchors can disambiguate delta,
    #    plus 128 B-aligned bases <= pc_min whenever sass_offsets is available.
    if sass_offsets:
        if has_sass_anchors:
            sweep = min(0x1000, max_sass + 1)
            for delta in range(0, sweep, 0x10):
                _add_cand(pc_min - delta)
        pc_min_al = pc_min & ~0x7F
        for delta in range(0, min(0x800, max_sass + 1), 0x80):
            _add_cand(pc_min_al - delta)
        if has_sass_anchors:
            for cs in cluster_starts[:6]:
                cs_al = cs & ~0x7F
                for delta in range(0, min(0x800, max_sass + 1), 0x80):
                    _add_cand(cs_al - delta)
    for cs in cluster_starts:
        _add_cand(cs)
        _add_cand(cs & ~0x7F)
    for ap in aligned_pcs:
        _add_cand(ap)

    if not cand_bases:
        return pc_min

    # Precompute normalized CUPTI distributions & prefix sums for O(log U) window/range checks
    cup_set = set(cupti_counts.keys())
    n_cup = len(cup_set)
    cup_tot = sum(cupti_counts.values()) if cupti_counts else 0
    cup_pc_frac = {o: c / cup_tot for o, c in cupti_counts.items()} if cup_tot > 0 else {}
    cst = cupti_stalls or {}
    cst_tot = sum(cst.values()) if cst else 0
    cup_st_frac = {k: c / cst_tot for k, c in cst.items()} if cst_tot > 0 else {}
    cum_counts = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))

    # Score every candidate base
    scored: list[tuple[int, int, float, float, float, float, float, int, int, int, int]] = []
    max_c_hits = 0
    for base in cand_bases:
        lo_i = int(np.searchsorted(uniq_pcs, base, side="left"))
        in_range = total_samples - int(cum_counts[lo_i])
        if in_range * 2 < total_samples:
            continue
        no_neg = 1 if lo_i == 0 else 0
        neg_frac = ((total_samples - in_range) / total_samples) if total_samples > 0 else 0.0
        # Penalize bases that push observed samples of this function to negative pc_offset (< 0),
        # preventing truncated-CUPTI or hot-loop aliases from anchoring past START: (0x0000) while
        # still allowing full-kernel CUPTI or out-of-span SASS evidence to skip preceding helper tails.
        neg_pen = 0 if no_neg else ((650 if (cupti_truncated or not cupti_counts) else 400) + round(neg_frac * 1500))
        if cup_set:
            hi_i = int(np.searchsorted(uniq_pcs, base + cup_max, side="right"))
            win_tot = int(cum_counts[hi_i]) - int(cum_counts[lo_i])
        else:
            win_tot = 0
        inv_win = (1.0 / win_tot) if win_tot > 0 else 0.0

        c_hits = 0
        c_pc_ov = 0.0
        in_sass = 0
        for p, cnt in zip(uniq_list[lo_i:], cnt_list[lo_i:]):
            off = p - base
            if cup_set and off <= cup_max and off in cup_set:
                c_hits += 1
                pf = cnt * inv_win
                cf = cup_pc_frac[off]
                c_pc_ov += pf if pf < cf else cf
            if sass_offsets is not None and off <= max_sass and off in sass_offsets:
                in_sass += cnt
        if c_hits > max_c_hits:
            max_c_hits = c_hits

        c_st_ov = 0.0
        if cup_st_frac and pma_stall_cnt and c_hits > 0 and inv_win > 0.0:
            for (p, sname), c in pma_stall_cnt.items():
                off = p - base
                if 0 <= off <= cup_max:
                    cf = cup_st_frac.get((off, sname))
                    if cf is not None:
                        pf = c * inv_win
                        c_st_ov += pf if pf < cf else cf

        s_anch = 0.0
        if has_sass_anchors:
            matched_anch = 0
            for sname, pcs_cnt in anchor_pma.items():
                aset = sass_anchors[sname]
                if not aset:
                    continue
                for p, cnt in pcs_cnt:
                    if (p - base) in aset:
                        matched_anch += cnt
            s_anch = matched_anch / anchor_tot

        c_hit_frac = (c_hits / n_cup) if n_cup > 0 else 0.0
        in_sass_frac = (in_sass / total_samples) if sass_offsets else 0.0
        aligned = 1 if (base & 0x7F) == 0 else 0
        scored.append((base, c_hits, c_hit_frac, c_st_ov, c_pc_ov, s_anch, in_sass_frac, aligned, in_range, no_neg, neg_pen))

    if not scored:
        return pc_min

    # Disqualify shifted bases that push a large fraction of samples outside [0, max_sass]
    # (e.g. truncated ELF st_size causing a hot inner-loop PC to alias onto a prefix CUPTI offset).
    if sass_offsets:
        max_in_sass = max(x[6] for x in scored)
        if max_in_sass >= 0.80:
            floor = max_in_sass - 0.10
            filtered = [x for x in scored if x[6] >= floor]
            if filtered:
                scored = filtered
                max_c_hits = max(x[1] for x in scored)

    if cupti_truncated and max_c_hits >= 3:
        best = max(
            scored,
            key=lambda x: (
                round(x[6] * 1500) + round(x[5] * 1200) + round(x[2] * 400) + round(x[3] * 500) + round(x[4] * 500) - x[10],
                x[9],
                x[1],
                x[7],
                x[8],
                -x[0],
            ),
        )
    elif max_c_hits >= 3:
        best = max(
            scored,
            key=lambda x: (
                round(x[6] * 1500) + round(x[3] * 1000) + round(x[4] * 1000) + round(x[2] * 500) + round(x[5] * 500) - x[10],
                x[9],
                x[1],
                x[7],
                x[8],
                -x[0],
            ),
        )
    elif cupti_truncated:
        best = max(
            scored,
            key=lambda x: (
                round(x[5] * 1000) + round(x[6] * 1000) + round(x[2] * 300) - x[10],
                x[9],
                x[1],
                round(x[4] * 1000),
                x[7],
                x[8],
                -x[0],
            ),
        )
    else:
        best = max(
            scored,
            key=lambda x: (
                round(x[5] * 1000) + round(x[6] * 1000) + round(x[2] * 500) + round(x[3] * 1000) + round(x[4] * 1000) - x[10],
                x[9],
                x[1],
                x[7],
                x[8],
                -x[0],
            ),
        )
    return best[0]


def _filter_sass_rows_for_kernel(
    all_sass_rows: list[dict] | None,
    kernel_name: str,
) -> tuple[list[dict] | None, set[int] | None]:
    """Return SASS rows and pc_offset set belonging strictly to `kernel_name` (or `(None, None)` if absent)."""
    if not all_sass_rows or not kernel_name:
        return None, None
    exact = [r for r in all_sass_rows if str(r.get("func", "")) == kernel_name]
    matched = exact if exact else [r for r in all_sass_rows if kernel_name in str(r.get("func", ""))]
    if not matched:
        return None, None
    return matched, {int(r["pc_offset"]) for r in matched}


def _split_va_clusters(pcs: np.ndarray, gap: int = 0x100000) -> list[tuple[int, int]]:
    """Return sorted disjoint `[lo_pc, hi_pc]` VA intervals separated by at least `gap` bytes (default 1 MiB)."""
    if len(pcs) == 0:
        return []
    up = np.unique(pcs)
    if len(up) <= 1:
        v = int(up[0])
        return [(v, v)]
    splits = np.flatnonzero(np.diff(up) >= gap) + 1
    if len(splits) == 0:
        return [(int(up[0]), int(up[-1]))]
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(up)]))
    return [(int(up[s]), int(up[e - 1])) for s, e in zip(starts.tolist(), ends.tolist())]


def _calibrate_group_offsets(
    pcs: np.ndarray,
    stalls: np.ndarray,
    km: dict[int, str],
    cupti_counts: dict[int, int],
    cupti_stalls: dict[tuple[int, str], int],
    sass_rows: list[dict] | None,
    sass_offs: set[int] | None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Calibrate `(pc - base)` offsets for a single kernel group, splitting distant VA reloads if present."""
    if len(pcs) == 0:
        return np.empty(0, dtype=np.int64)
    clusters = _split_va_clusters(pcs)
    if len(clusters) == 1:
        base = _calibrate_pc_base(
            pcs, cupti_counts, sass_offsets=sass_offs,
            stalls=stalls, keymap=km, cupti_stalls=cupti_stalls, sass_rows=sass_rows,
            weights=weights,
        )
        return pcs.astype(np.int64) - int(base)
    out = np.empty(len(pcs), dtype=np.int64)
    for lo, hi in clusters:
        cm = (pcs >= lo) & (pcs <= hi)
        base = _calibrate_pc_base(
            pcs[cm], cupti_counts, sass_offsets=sass_offs,
            stalls=stalls[cm], keymap=km, cupti_stalls=cupti_stalls, sass_rows=sass_rows,
            weights=weights[cm] if weights is not None else None,
        )
        out[cm] = pcs[cm].astype(np.int64) - int(base)
    return out


def _calibrate_va_clusters_fallback(
    pcs: np.ndarray,
    stalls: np.ndarray,
    km: dict[int, str],
    launches_kernels: list[tuple[str, int, list[Path]]],
    all_sass_rows: list[dict] | None,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Match distant VA clusters (`>= 1 MiB` apart) to kernels when `*_ioctl.log` range slices are unavailable."""
    clusters = _split_va_clusters(pcs)
    if len(clusters) < 2 or len(launches_kernels) < 2:
        return None
    func_names = [kn for kn, _, _ in launches_kernels]
    k_meta: list[tuple[str, int, dict[int, int], dict[tuple[int, str], int], list[dict] | None, set[int] | None]] = []
    for kn, l_samp, csv_list in launches_kernels:
        cc, cs = _load_cupti_pc_data(csv_list, kernel=kn)
        sr, so = _filter_sass_rows_for_kernel(all_sass_rows, kn)
        k_meta.append((kn, l_samp, cc, cs, sr, so))

    pc_offsets = np.empty(len(pcs), dtype=np.int64)
    func_ids = np.full(len(pcs), -1, dtype=np.int32)
    for lo, hi in clusters:
        cm = (pcs >= lo) & (pcs <= hi)
        c_pcs = pcs[cm]
        c_st = stalls[cm]
        c_w = weights[cm] if weights is not None else None
        c_tot = int(c_w.sum()) if c_w is not None else int(len(c_pcs))
        c_span = hi - lo

        best_score = (-1.0, -1.0, -1.0)
        best_gid = 0
        best_base = lo
        for gid, (kn, l_samp, cc, cs, sr, so) in enumerate(k_meta):
            base = _calibrate_pc_base(
                c_pcs, cc, sass_offsets=so,
                stalls=c_st, keymap=km, cupti_stalls=cs, sass_rows=sr,
                weights=c_w,
            )
            offs = c_pcs.astype(np.int64) - int(base)
            # Fraction of cluster samples that land inside kernel's SASS disassembly span
            if so:
                max_so = max(so)
                in_sass_mask = (offs >= 0) & (offs <= max_so) & np.isin(offs, list(so))
                sass_frac = (float(c_w[in_sass_mask].sum()) / c_tot) if (c_w is not None and c_tot > 0) else (float(in_sass_mask.mean()) if len(offs) else 0.0)
                span_ok = 1.0 if c_span <= max_so + 0x100 else 0.0
            else:
                sass_frac = 0.0
                span_ok = 0.5
            # Fraction of CUPTI offsets hit
            if cc:
                u_offs = set(offs.tolist())
                cup_hit = sum(1 for o in cc if o in u_offs) / len(cc)
            else:
                cup_hit = 0.0
            # Sample-count closeness (especially decisive when ELF st_size truncated CUPTI CSV)
            if l_samp > 0 and c_tot > 0:
                cnt_sim = min(c_tot, l_samp) / max(c_tot, l_samp)
            else:
                cnt_sim = 0.0
            score = (round(sass_frac * 1000 + span_ok * 400 + cup_hit * 500 + cnt_sim * 600), sass_frac, cnt_sim)
            if score > best_score:
                best_score = score
                best_gid = gid
                best_base = base
        pc_offsets[cm] = c_pcs.astype(np.int64) - int(best_base)
        func_ids[cm] = best_gid
    return pc_offsets, func_ids, func_names


def _prepare_slice_groups(
    range_slices: list[tuple[int, int, int, str]] | None,
) -> tuple[list[tuple[int, int, int]], list[str], dict[int, list[int]]]:
    """Convert `[(range_idx, b_start, b_end, kernel_name), ...]` into compact slice groups."""
    if not range_slices:
        return [], [], {}
    name_to_gid: dict[str, int] = {}
    func_names: list[str] = []
    group_rids: dict[int, list[int]] = {}
    grouped_slices: list[tuple[int, int, int]] = []
    for rid, s0, s1, kn in range_slices:
        if s1 <= s0:
            continue
        k = kn or ""
        gid = name_to_gid.get(k)
        if gid is None:
            gid = len(func_names)
            name_to_gid[k] = gid
            func_names.append(k)
            group_rids[gid] = []
        if rid not in group_rids[gid]:
            group_rids[gid].append(rid)
        grouped_slices.append((s0, s1, gid))
    return grouped_slices, func_names, group_rids


def decode_pma(
    pma_path: str | Path,
    arch: str = "auto",
    cupti_csv: str | Path | list[Path] | None = None,
    kernel: str = "",
    sass_offsets: set[int] | None = None,
    sass_rows: list[dict] | None = None,
    *,
    range_slices: list[tuple[int, int, int, str]] | None = None,
    cupti_csv_by_range: dict[int, Path] | None = None,
    all_sass_rows: list[dict] | None = None,
    launches_kernels: list[tuple[str, int, list[Path]]] | None = None,
) -> tuple[np.ndarray, dict, dict[int, str]]:
    """Decode raw PMA packets into a structured PC_DTYPE array, topology dict, and stall keymap.

    arch: "sm_90", "sm_100", "sm_120", or "auto" (distinguishes sm_120 vs sm_90/100 from b8 bits).
    When `range_slices` (`[(range_idx, b_start, b_end, kernel_name), ...]`) is supplied from `*_ioctl.log`,
    each launch's PMA packets are reassembled and base-calibrated strictly against that launch's kernel,
    eliminating multi-module cross-attribution even when a cubin has a truncated ELF `.symtab` `st_size`.
    """
    pkts = raw_pma_packets(pma_path)
    grouped_slices, func_names, group_rids = _prepare_slice_groups(range_slices)

    if grouped_slices:
        rec_parts: list[np.ndarray] = []
        unit_parts: list[np.ndarray] = []
        seq_parts: list[np.ndarray] = []
        pkt_parts: list[np.ndarray] = []
        gid_parts: list[np.ndarray] = []
        unit_seq_off: dict[int, int] = {}
        n_pkts = len(pkts)
        for s0, s1, gid in grouped_slices:
            p0 = s0 // 32
            p1 = min(s1 // 32, n_pkts)
            if p1 <= p0:
                continue
            r_s, u_s, sq_s, pi_s = _extract_9b_records(pkts[p0:p1])
            if len(r_s) == 0:
                continue
            # Preserve monotonic per-unit seq across slices
            for u_val in np.unique(u_s).tolist():
                um = (u_s == u_val)
                prev = unit_seq_off.get(u_val, 0)
                if prev:
                    sq_s[um] += prev
                unit_seq_off[u_val] = prev + int(np.count_nonzero(um))
            rec_parts.append(r_s)
            unit_parts.append(u_s)
            seq_parts.append(sq_s)
            pkt_parts.append(pi_s + np.int32(p0))
            gid_parts.append(np.full(len(r_s), gid, dtype=np.int32))
        if rec_parts:
            recs = np.vstack(rec_parts)
            units = np.concatenate(unit_parts)
            seqs = np.concatenate(seq_parts)
            pkt_idxs = np.concatenate(pkt_parts)
            func_ids = np.concatenate(gid_parts)
        else:
            recs = np.empty((0, 9), np.uint8)
            units = np.empty(0, np.uint16)
            seqs = np.empty(0, np.int32)
            pkt_idxs = np.empty(0, np.int32)
            func_ids = np.empty(0, np.int32)
    else:
        recs, units, seqs, pkt_idxs = _extract_9b_records(pkts)
        func_ids = np.full(len(recs), -1, dtype=np.int32)

    n = len(recs)
    if n == 0:
        topo = infer_topology(units, arch=arch)
        return np.empty(0, dtype=PC_DTYPE), topo, KEYMAPS.get(arch, SM100_KEYMAP)

    lo = recs[:, :8].copy().view(np.uint64).ravel()
    b8 = recs[:, 8]

    if arch == "auto":
        # On sm_90 / sm_100, b8 is 0x3f or 0x7f (low 6 bits all 1s); on sm_120, b8[7:4]=warp_in_smsp, b8[3]=not_issued.
        frac_3f7f = float(np.mean((b8 & 0x3F) == 0x3F))
        if frac_3f7f <= 0.8:
            arch = "sm_120"
        else:
            # Distinguish sm_100 vs sm_90 from PMA unit IDs when possible
            matched = _match_arch_topo(sorted(int(u) for u in np.unique(units)), arch="auto")
            arch = matched[0] if (matched and matched[0] in ("sm_100", "sm_90")) else "sm_100"

    topo = infer_topology(units, arch=arch)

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

    km = KEYMAPS.get(arch, SM100_KEYMAP)
    if grouped_slices:
        pc_offset = np.empty(n, dtype=np.int64)
        csv_map = cupti_csv_by_range or {}
        sr_pool = all_sass_rows if all_sass_rows is not None else sass_rows
        for gid, g_kn in enumerate(func_names):
            gm = (func_ids == gid)
            if not np.any(gm):
                continue
            g_csvs = [csv_map[r] for r in group_rids.get(gid, []) if r in csv_map]
            g_cc, g_cs = _load_cupti_pc_data(g_csvs or cupti_csv, kernel=g_kn)
            g_sr, g_so = _filter_sass_rows_for_kernel(sr_pool, g_kn)
            pc_offset[gm] = _calibrate_group_offsets(
                pc[gm], stall[gm], km, g_cc, g_cs, g_sr, g_so,
            )
        topo["_func_names"] = list(func_names)
    else:
        va_res = (
            _calibrate_va_clusters_fallback(
                pc, stall, km, launches_kernels,
                all_sass_rows if all_sass_rows is not None else sass_rows,
            )
            if launches_kernels else None
        )
        if va_res is not None:
            pc_offset, func_ids, va_fnames = va_res
            topo["_func_names"] = list(va_fnames)
        else:
            cupti_counts, cupti_stalls = _load_cupti_pc_data(cupti_csv, kernel=kernel)
            base = _calibrate_pc_base(
                pc, cupti_counts, sass_offsets=sass_offsets,
                stalls=stall, keymap=km, cupti_stalls=cupti_stalls, sass_rows=sass_rows,
            )
            pc_offset = pc.astype(np.int64) - int(base)

    out = np.empty(n, dtype=PC_DTYPE)
    u2sm = topo["unit_to_sm"]
    u2slot = topo["unit_to_slot"]
    u2die = topo["unit_to_die"]
    u2gt = topo["unit_to_gpc_tpc"]
    lut_sz = int(units.max()) + 1
    lut_sm = np.empty(lut_sz, dtype=np.int16)
    lut_slot = np.empty(lut_sz, dtype=np.int16)
    lut_die = np.empty(lut_sz, dtype=np.int8)
    lut_gpc = np.empty(lut_sz, dtype=np.int16)
    lut_tpc = np.empty(lut_sz, dtype=np.int16)
    for u, sm in u2sm.items():
        lut_sm[u] = sm
        lut_slot[u] = u2slot[u]
        lut_die[u] = u2die[u]
        g, t = u2gt[u]
        lut_gpc[u] = g
        lut_tpc[u] = t
    out["sm_id"] = lut_sm[units]
    out["slot"] = lut_slot[units]
    out["die"] = lut_die[units]
    out["unit"] = units
    out["gpc"] = lut_gpc[units]
    out["tpc"] = lut_tpc[units]
    out["seq"] = seqs
    out["pkt_idx"] = pkt_idxs
    out["pc"] = pc
    out["pc_offset"] = pc_offset
    out["warp"] = warp
    out["smsp"] = smsp
    out["stall_key"] = stall
    out["not_issued"] = not_issued
    out["func_id"] = func_ids
    return out, topo, KEYMAPS.get(arch, SM100_KEYMAP)


_PMA_C_LIB: ctypes.CDLL | None | bool = False


def _load_pma_c_lib() -> ctypes.CDLL | None:
    global _PMA_C_LIB
    if _PMA_C_LIB is not False:
        return _PMA_C_LIB if isinstance(_PMA_C_LIB, ctypes.CDLL) else None
    so_path = Path(__file__).resolve().parent.parent / "native" / "build" / "libargus_pma.so"
    if not so_path.is_file():
        _PMA_C_LIB = None
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.argus_pma_aggregate.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_int8)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.argus_pma_aggregate.restype = ctypes.c_int
        if hasattr(lib, "argus_pma_aggregate_slices"):
            lib.argus_pma_aggregate_slices.argtypes = [
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_int8)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.argus_pma_aggregate_slices.restype = ctypes.c_int
        lib.argus_pma_free.argtypes = [ctypes.c_void_p]
        lib.argus_pma_free.restype = None
        _PMA_C_LIB = lib
        return lib
    except OSError:
        _PMA_C_LIB = None
        return None


def _agg_from_c(
    pma_path: Path,
    arch: str,
    grouped_slices: list[tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, bool] | None:
    lib = _load_pma_c_lib()
    if lib is None:
        return None
    if grouped_slices and not hasattr(lib, "argus_pma_aggregate_slices"):
        return None
    arch_mode = 2 if arch == "sm_120" else (1 if arch in ("sm_90", "sm_100") else 0)
    p_pc = ctypes.POINTER(ctypes.c_uint64)()
    p_cnt = ctypes.POINTER(ctypes.c_uint64)()
    p_unit = ctypes.POINTER(ctypes.c_uint16)()
    p_warp = ctypes.POINTER(ctypes.c_uint8)()
    p_smsp = ctypes.POINTER(ctypes.c_int8)()
    p_stall = ctypes.POINTER(ctypes.c_uint8)()
    p_ni = ctypes.POINTER(ctypes.c_uint8)()
    p_grp = ctypes.POINTER(ctypes.c_int32)()
    n_rows = ctypes.c_size_t(0)
    tot_samples = ctypes.c_uint64(0)
    is_sm120 = ctypes.c_int(0)
    if grouped_slices:
        s_starts = np.asarray([s[0] for s in grouped_slices], dtype=np.uint64)
        s_ends = np.asarray([s[1] for s in grouped_slices], dtype=np.uint64)
        s_grps = np.asarray([s[2] for s in grouped_slices], dtype=np.int32)
        rc = lib.argus_pma_aggregate_slices(
            str(pma_path).encode(),
            arch_mode,
            s_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            s_ends.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            s_grps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(grouped_slices),
            ctypes.byref(p_pc), ctypes.byref(p_cnt), ctypes.byref(p_unit),
            ctypes.byref(p_warp), ctypes.byref(p_smsp), ctypes.byref(p_stall), ctypes.byref(p_ni),
            ctypes.byref(p_grp),
            ctypes.byref(n_rows), ctypes.byref(tot_samples), ctypes.byref(is_sm120),
        )
    else:
        rc = lib.argus_pma_aggregate(
            str(pma_path).encode(),
            arch_mode,
            ctypes.byref(p_pc), ctypes.byref(p_cnt), ctypes.byref(p_unit),
            ctypes.byref(p_warp), ctypes.byref(p_smsp), ctypes.byref(p_stall), ctypes.byref(p_ni),
            ctypes.byref(n_rows), ctypes.byref(tot_samples), ctypes.byref(is_sm120),
        )
    if rc != 0:
        return None
    try:
        n = int(n_rows.value)
        if n == 0:
            return (
                np.empty(0, np.uint64), np.empty(0, np.uint64), np.empty(0, np.uint16),
                np.empty(0, np.uint8), np.empty(0, np.int8), np.empty(0, np.uint8),
                np.empty(0, np.uint8), np.empty(0, np.int32), 0, bool(is_sm120.value),
            )
        pcs = np.ctypeslib.as_array(p_pc, shape=(n,)).copy()
        cnts = np.ctypeslib.as_array(p_cnt, shape=(n,)).copy()
        units = np.ctypeslib.as_array(p_unit, shape=(n,)).copy()
        warps = np.ctypeslib.as_array(p_warp, shape=(n,)).copy()
        smsps = np.ctypeslib.as_array(p_smsp, shape=(n,)).copy()
        stalls = np.ctypeslib.as_array(p_stall, shape=(n,)).copy()
        nis = np.ctypeslib.as_array(p_ni, shape=(n,)).copy()
        grps = np.ctypeslib.as_array(p_grp, shape=(n,)).copy() if (grouped_slices and p_grp) else np.full(n, -1, dtype=np.int32)
        return pcs, cnts, units, warps, smsps, stalls, nis, grps, int(tot_samples.value), bool(is_sm120.value)
    finally:
        for ptr in (p_pc, p_cnt, p_unit, p_warp, p_smsp, p_stall, p_ni, p_grp):
            if ptr:
                lib.argus_pma_free(ctypes.cast(ptr, ctypes.c_void_p))


def decode_pma_agg(
    pma_path: str | Path,
    arch: str = "auto",
    cupti_csv: str | Path | list[Path] | None = None,
    kernel: str = "",
    sass_offsets: set[int] | None = None,
    sass_rows: list[dict] | None = None,
    *,
    range_slices: list[tuple[int, int, int, str]] | None = None,
    cupti_csv_by_range: dict[int, Path] | None = None,
    all_sass_rows: list[dict] | None = None,
    launches_kernels: list[tuple[str, int, list[Path]]] | None = None,
    _use_c: bool = True,
) -> tuple[np.ndarray, dict, dict[int, str], int]:
    """Stream-aggregate raw PMA packets directly into unique (func_id, unit, warp, smsp, pc, stall_key, not_issued, samples).

    Uses the C99 streaming accelerator (`libargus_pma.so`) when built (<0.2 s and <32 MB RAM on 50M+ samples),
    falling back transparently to pure NumPy otherwise. Produces bit-identical pc_agg counts, pc_base
    calibration, topology, and keymap to `decode_pma()`.
    """
    p = Path(pma_path)
    grouped_slices, func_names, group_rids = _prepare_slice_groups(range_slices)
    c_res = _agg_from_c(p, arch, grouped_slices=grouped_slices or None) if _use_c else None
    if c_res is not None:
        pcs, cnts, units, warps, smsps, stalls, nis, func_ids, total_samples, is_sm120 = c_res
        if len(pcs) == 0:
            topo = infer_topology(units, arch=arch)
            return np.empty(0, dtype=PC_AGG_DTYPE), topo, KEYMAPS.get(arch, SM100_KEYMAP), 0
        eff_arch = arch
        if eff_arch == "auto":
            if is_sm120:
                eff_arch = "sm_120"
            else:
                matched = _match_arch_topo(sorted(int(u) for u in np.unique(units)), arch="auto")
                eff_arch = matched[0] if (matched and matched[0] in ("sm_100", "sm_90")) else "sm_100"
        topo = infer_topology(units, arch=eff_arch)
        km = KEYMAPS.get(eff_arch, SM100_KEYMAP)
        n = len(pcs)
        if grouped_slices:
            pc_offset = np.empty(n, dtype=np.int64)
            csv_map = cupti_csv_by_range or {}
            sr_pool = all_sass_rows if all_sass_rows is not None else sass_rows
            for gid, g_kn in enumerate(func_names):
                gm = (func_ids == gid)
                if not np.any(gm):
                    continue
                g_csvs = [csv_map[r] for r in group_rids.get(gid, []) if r in csv_map]
                g_cc, g_cs = _load_cupti_pc_data(g_csvs or cupti_csv, kernel=g_kn)
                g_sr, g_so = _filter_sass_rows_for_kernel(sr_pool, g_kn)
                pc_offset[gm] = _calibrate_group_offsets(
                    pcs[gm], stalls[gm], km, g_cc, g_cs, g_sr, g_so, weights=cnts[gm],
                )
            topo["_func_names"] = list(func_names)
        else:
            va_res = (
                _calibrate_va_clusters_fallback(
                    pcs, stalls, km, launches_kernels,
                    all_sass_rows if all_sass_rows is not None else sass_rows,
                    weights=cnts,
                )
                if launches_kernels else None
            )
            if va_res is not None:
                pc_offset, func_ids, va_fnames = va_res
                topo["_func_names"] = list(va_fnames)
            else:
                cupti_counts, cupti_stalls = _load_cupti_pc_data(cupti_csv, kernel=kernel)
                base = _calibrate_pc_base(
                    pcs, cupti_counts, sass_offsets=sass_offsets,
                    stalls=stalls, keymap=km, cupti_stalls=cupti_stalls, sass_rows=sass_rows,
                    weights=cnts,
                )
                pc_offset = pcs.astype(np.int64) - int(base)
        out = np.empty(n, dtype=PC_AGG_DTYPE)
        u2sm = topo["unit_to_sm"]
        u2slot = topo["unit_to_slot"]
        u2die = topo["unit_to_die"]
        u2gt = topo["unit_to_gpc_tpc"]
        lut_sz = int(units.max()) + 1
        lut_sm = np.empty(lut_sz, dtype=np.int16)
        lut_slot = np.empty(lut_sz, dtype=np.int16)
        lut_die = np.empty(lut_sz, dtype=np.int8)
        lut_gpc = np.empty(lut_sz, dtype=np.int16)
        lut_tpc = np.empty(lut_sz, dtype=np.int16)
        for u, sm in u2sm.items():
            lut_sm[u] = sm
            lut_slot[u] = u2slot[u]
            lut_die[u] = u2die[u]
            g, t = u2gt[u]
            lut_gpc[u] = g
            lut_tpc[u] = t
        out["sm_id"] = lut_sm[units]
        out["slot"] = lut_slot[units]
        out["die"] = lut_die[units]
        out["unit"] = units
        out["gpc"] = lut_gpc[units]
        out["tpc"] = lut_tpc[units]
        out["pc"] = pcs
        out["pc_offset"] = pc_offset
        out["warp"] = warps
        out["smsp"] = smsps
        out["stall_key"] = stalls
        out["not_issued"] = nis
        out["samples"] = cnts
        out["func_id"] = func_ids
        return out, topo, km, total_samples

    # Pure-NumPy fallback when libargus_pma.so is not built
    pc, topo, km = decode_pma(
        p, arch=arch, cupti_csv=cupti_csv, kernel=kernel,
        sass_offsets=sass_offsets, sass_rows=sass_rows,
        range_slices=range_slices, cupti_csv_by_range=cupti_csv_by_range,
        all_sass_rows=all_sass_rows, launches_kernels=launches_kernels,
    )
    total_samples = int(len(pc))
    if total_samples == 0:
        return np.empty(0, dtype=PC_AGG_DTYPE), topo, km, 0
    sm_a = pc["sm_id"]
    off_a = pc["pc_offset"]
    wp_a = pc["warp"]
    sk_a = pc["stall_key"]
    ni_a = pc["not_issued"]
    fid_a = pc["func_id"]
    off_min = int(off_a.min())
    off_span = int(off_a.max()) - off_min
    fid_min = int(fid_a.min())
    fid_max = int(fid_a.max())
    if fid_min == fid_max and off_span < (1 << 40) and int(sm_a.min()) >= 0 and int(sm_a.max()) < 1024:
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
            ("func_id", np.int32), ("sm_id", np.int16), ("warp", np.uint8),
            ("pc_offset", np.int64), ("stall_key", np.uint8), ("not_issued", np.uint8),
        ])
        karr = np.empty(total_samples, dtype=key_dt)
        karr["func_id"] = fid_a
        karr["sm_id"] = sm_a
        karr["warp"] = wp_a
        karr["pc_offset"] = off_a
        karr["stall_key"] = sk_a
        karr["not_issued"] = ni_a
        _, first_idx, counts = np.unique(karr, return_index=True, return_counts=True)
    u_pc = pc[first_idx]
    out = np.empty(len(u_pc), dtype=PC_AGG_DTYPE)
    for col in ("sm_id", "slot", "die", "unit", "gpc", "tpc", "pc", "pc_offset", "warp", "smsp", "stall_key", "not_issued", "func_id"):
        out[col] = u_pc[col]
    out["samples"] = counts.astype(np.uint64)
    return out, topo, km, total_samples
