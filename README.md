# Argus Core

**Minimal, general GPU hardware telemetry primitives for Hopper (`sm_90`) and Blackwell (`sm_100` B200 / `sm_120`).**

No appliances, no prose reports, no hardcoded runtime structs. Just the five bare-metal tools that expose every physical observation NVIDIA silicon can emit, untouched and queryable from Python or SQL.

---

## Five Primitives

| Primitive | Native lib | What it gives you |
|---|---|---|
| **1. Raw PMA Tap** | `libargus_tap.so` | Untouched 32-byte raw PMA hardware stream (`*_pma.bin`) + RM `0xB0CC` control log + in-flight register-op override/append (`ARGUS_REGOVR`, `ARGUS_REGADD`). |
| **2. Joint PC Sampling** | `libargus_pc.so` | Strict `P=1` PC sampling preserving the exact ordered joint observation `(sm_id, gpc, tpc, warp, smsp, seq, pc, pc_offset, stall_key, not_issued)` that CUPTI/NCU aggregate away. |
| **3. Per-Unit CounterData (`pm` & `range`)** | `libargus_pm.so` | Any of 3,886+ CUPTI metrics (strict `P=1` single-pass by default) decoded via **UnitSight `LOPDATA` XOR** into **individual physical units**: every SM (148 on B200), every SMSP (592), every L1TEX (148), every L2 LTS slice (184), and every DRAM channel (64) — both per-range AND as **32 ns per-unit waveforms**! |
| **4. Programmable RM Register Engine** | `libargus_rm.so` + `argus_pm.cuh` | Zero-CUPTI multi-GPU RM `0xB2CC` register programming (`%pm0..%pm7` at `0x424800` or arbitrary `EXEC_REG_OPS`). With `mode=pc+rm` (`ARGUS_SMPC_ONLY=1`), runs **simultaneously with CUPTI PC Sampling on the exact same launch**. |
| **5. Minimal Query Layer** | `argus` (`numpy` + `sqlite3`) | `run = argus.open(dir)` -> `.pc()`, `.samples()`, `.units()`, `.sass()`, `.raw_pma()`, `.manifest()`, `.sql("SELECT ...")`, `.export_npz(...)`. Built-in `flock` queueing + void-capture auto-retry. |

---

## Quick Start

```bash
# 1. Build the 5 native primitives on the GPU host
python3 -m argus build

# 2. Discover any metric on the live GPU (3,886+ on B200)
python3 -m argus metrics l1tex
python3 -m argus metrics --pm lts

# 3. Capture per-unit 32 ns waveforms (every SM, L2 slice, DRAM channel) in 1 pass
python3 -m argus capture --mode pm --interval-ns 32 \
  --metrics sm__cycles_active.sum,sm__pipe_tensor_cycles_active_realtime.sum,lts__t_sectors_srcunit_tex.sum,dram__bytes_read.sum,dram__bytes_write.sum \
  --out ./cap_pm -- ./my_binary

# 4. Capture per-unit per-launch counters in 1 pass (zero replay; includes Range-only L1/L2 read metrics)
python3 -m argus capture --mode range --out ./cap_range -- ./my_binary

# 5. Capture raw joint PC samples (SM x warp x PC x stall x local order)
python3 -m argus capture --mode pc --period 8 --out ./cap_pc -- ./my_binary

# 6. Capture SIMULTANEOUS PC sampling + live in-kernel %pm0..%pm7 on the SAME launch
python3 -m argus capture --mode pc+rm --period 8 --out ./cap_both -- ./my_binary

# 7. Zero-edit Python drop-in
ARGUS_MODE=pm ARGUS_OUT=./cap python3 -c "import argus.auto; ..."
```

---

## Query From Python or SQL

```python
import argus

run = argus.open("./cap_pm")
run.info()                      # chip, launches, floorsweep, streams (alias for run.meta())
pc = run.pc()                   # structured numpy array: sm_id, gpc, tpc, warp, seq, pc_offset, stall_key, not_issued
s  = run.samples()              # exact int64 t_start_ns / t_end_ns + CUPTI metrics
u  = run.units()                # UnitSeries (dict-like): run.units("dram__bytes_read.sum").values -> (T, 64) CUPTI-scaled bytes; .raw_values -> exact uint64 hardware counts!
raw = run.raw_pma()             # untouched (N, 32) uint8 raw hardware packets

# Arbitrary SQL over pc_agg (fast pre-aggregated PC table), pc, samples, units, units_meta, sass, launches (+ ops, tensors, floors if --manifest supplied)
run.sql("SELECT unit_idx, SUM(val) AS cycles FROM units WHERE metric LIKE '%cycles_active%' GROUP BY unit_idx ORDER BY cycles DESC LIMIT 10")
run.sql("SELECT p.pc_offset, p.stall, s.op, SUM(p.samples) n FROM pc_agg p LEFT JOIN sass s ON p.func=s.func AND p.pc_offset=s.pc_offset GROUP BY p.pc_offset, p.stall ORDER BY n DESC LIMIT 10")
```

### Optional Compiler Manifest (`--manifest plan.json`) & Device Op-Marks (`--op-marks`)

Argus hardcodes zero runtime structs. Pass any JSON with optional `ops` (`id, name, kind, t_start_ns, t_end_ns, pc_start, pc_end` + **any extra scalar compiler columns** such as `M, N, K, flops, n_mma`), `tensors` (`name, addr, size_bytes, role` + extra scalar columns), and `floors` (1-row table of compiler byte/cycle floors such as `d_star_dag_bytes, l2_star_dag_bytes, persist_arena_bytes`). For single-launch persistent megakernels, emit 32-byte `ArgusOpMark` records with `argus_mark_op(ring, idx, op_id)` from `native/argus_pm.cuh` and pass `--op-marks marks.bin` to expose `op_marks(sm_id, op_id, t_ns, pm0, pm1, pm2, pm3)` directly in SQL.

> **Note on timing under CUPTI Range/PM:** Synchronous CUPTI range/LOPDATA counter teardown runs inside the launch callback before post-launch `cudaEventRecord` completes, which can inflate in-app `cudaEventElapsedTime` by hundreds of milliseconds (e.g., `600-1500 ms` on a `1 ms` kernel). Always read `launches.wall_us` or `samples.t_start_ns`/`t_end_ns` for launch duration during active profiling.

---

## Hardware-Verified Facts (Blackwell B200 `sm_100` & Hopper `sm_90`)

- **Per-unit `LOPDATA` XOR:** Bit-exact `sum(unit_values) == block_sum == CUPTI` verified on B200 across all 148 SMs (exact 160-slot GPC floorsweep mask `[18,20,12,20,18,20,20,20]`), 592 SMSPs, 148 L1TEX, 184 LTS L2 slices, and 64 DRAM subpartitions — both Range Profiler and PM Sampling.
- **Simultaneous capture:** CUPTI PC Sampling (`PM_AREA_PC_SAMPLER`) + RM SM-PM `%pm0..%pm7` (`PM_AREA_SMPC` only, `mode=pc+rm`) run simultaneously on the exact same B200 launch with zero sample loss. CUPTI PC Sampling + CUPTI PM Sampling contend on PMA channel 0 inside `libcupti` and should be run as sibling single-pass captures.
- **`%pm0..%pm7` scope:** Verified on B200 — `PM0..PM3` count the local SMSP; `PM4..PM7` count Bank B / SM.
- **`sm__cycles_elapsed.sum` (per-TPC elapsed cycles):** Included in the default `P=1` `range` list (74 TPCs on B200, `scale=2.0`, so per-SM elapsed cycles = `max(val) / 2.0` and total SM-cycles = `sum(val)`). Essential on Blackwell asynchronous `TCGEN05` (`UTCQMMA.2CTA`) kernels where warps sleep in `TRYWAIT` while Tensor Cores execute asynchronously in TMEM, causing `sm__cycles_active.sum` to undercount true elapsed cycles.
- **L2 read metrics (pre- vs post-TMA multicast):**
  - `lts__t_sectors_srcunit_tex_op_read.sum` (184 LTS slices on B200, `× 32 B`, included in default `P=1` `range` list) measures **pre-multicast L2 TEX/TMA slice reads** (excludes L2 writes/atomics and reflects true 4CTA/8CTA TMA multicast L2 read savings). In `pm` sampling mode, the default `P=1` list includes `lts__t_sectors_srcunit_tex.sum` (the PM-sampling-supported TEX/TMA LTS slice counter).
  - `l1tex__m_xbar2l1tex_read_bytes.sum` (148 SMs on B200) measures **post-fanout L1TEX ingress** (byte-exact for unicast without remote-die double-counting, but counts each multicast destination SM).
  - `lts__t_sectors.sum` includes reads, writes, and atomics.

---

## Filing Telemetry Wishes & Issues (For Agents)

```bash
gh issue create -R Bankminer78/argus-core -l telemetry-wish \
  -t "Short title of missing signal or primitive" \
  -b "GPU/CUDA, what observation was missing, workaround used, minimal interface idea"
```

