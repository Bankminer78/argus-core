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

# 4b. Strict P=1 L2 persisting vs normal vs evict_first miss/hit attribution (verified on B200 GB100)
python3 -m argus capture --mode range --strict-metrics --metrics @l2-miss --manifest plan.json --out ./cap_l2miss -- ./my_binary
python3 -m argus capture --mode range --strict-metrics --metrics @l2-hit  --manifest plan.json --out ./cap_l2hit  -- ./my_binary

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
run.info()                      # chip, launches, floorsweep, unit_counters (with unit_domain & per_sm_divisor)
run.schema()                    # {table_name: [col_names...]} instant SQLite schema introspection (no eager pc load)
pc = run.pc()                   # structured numpy array: sm_id, slot, die, gpc, tpc, warp (hw slot), seq, pc_offset, stall_key, not_issued
s  = run.samples()              # dict[str, np.ndarray]: exact int64 idx/range/t_start_ns/t_end_ns + float64 metrics (stacks multi-launch r0..rN-1!)
u  = run.units()                # UnitSeries (dict-like, stacked across launches): run.units("dram__bytes_read.sum") supports .shape, [launch_idx], np.asarray(...) -> (T, 64) CUPTI-scaled bytes; .raw_values -> exact uint64 counts!
tc_sm = run.per_sm("sm__pipe_tensor_cycles_active.sum")  # canonical (T, 148) float64 per-SM array (auto-normalizes 592-SMSP /4 and 74-TPC -> 148-SM!)
el_sm = run.per_sm("sm__cycles_elapsed.sum")             # canonical (T, 148) float64 -> tc_sm / el_sm is direct per-SM Cycle MFU!
f = run.floors()                                         # 3-floor summary dict for last range (incl. dram_read_tbs / dram_write_tbs / dram_total_tbs / dram_bytes_per_clk for 0-MMA bandwidth-bound kernels; supports kernel="kmin", "all" / None / floors_all(), "sum", "avg"/"median" with skip=1; plus run.range_indices(kernel="kmin"))
# Note: cmfu_slowest_sm uses active_cycles_max_sm (CUPTI-boundary-free end-to-end Cycle MFU), whereas cmfu_elapsed includes CUPTI AutoRange prologue/epilogue idle serialization clocks (cupti_boundary_idle_cycles).
# Note: l2_warm_entry=True flags warm-L2 entry (dram_read_bytes < 0.5 * d_star_bytes); pass `--flush-l2` (once at capture entry) or `--flush-l2-each-range` (before every captured range for cold DRAM D* across multi-iteration <=L2 workloads), or call `argus.flush_l2()` before `cudaProfilerStart()`, to scrub L2 (>=2x L2, min 256 MiB).
run.set_pc_roles({"D": [(0x0250, 0x2140), (0x21d0, 0x4480)], "M": [(0x4750, 0x6040)], "L": [(0x6040, 0x7000)]})  # PC-range or warp-slot role mapping (or `--pc-roles "kmin@0-7:D,kmin@8-11:ML"` / `--pc-roles "0-7:D,8-11:ML"` / `--pc-roles regions.json`)
raw = run.raw_pma()             # untouched (N, 32) uint8 raw hardware packets

# Arbitrary SQL over lazy-loaded tables:
#   sass(func, pc_offset, op, text, hex, ctl_hex, ctl_stall, ctl_yield, ctl_wb, ctl_rb, ctl_wait_mask)
#     # sm_70..sm_120 64-bit control word: ctl_stall 0..15 (hi[44:41]), ctl_yield 1=yield/0=no-yield (hi[45]==0),
#     # ctl_wb/ctl_rb 0..5=SB0..SB5 or -1=none (hi[48:46], hi[51:49]), ctl_wait_mask 0..63 (hi[57:52])
#   pc_sass(func, pc_offset, pc_hex, role, stall, samples, pct_of_func, inst, ctl_stall, ctl_yield, ctl_wb, ctl_rb, ctl_wait_mask, op)  # built-in lazily materialized indexed table (also pc_sass_by_role with pct_of_role, and run.pc_hotblocks(role="D", block_bytes=512) for L1I footprint & 32 KB set-aliasing)
#   pc_agg(sm_id, slot, die, warp, func, pc_offset, stall_key, stall, not_issued, samples, role)
#   pc(sm_id, slot, die, unit, gpc, tpc, seq, pkt_idx, pc, pc_offset, warp, smsp, stall_key, stall, not_issued, func, role)
#   samples(idx, range, t_start_ns, t_end_ns, <metric_cols...>)
#   units(seg, range_idx, t_start_ns, t_end_ns, counter_idx, metric, unit_idx, slot, die, raw_val, val)
#   units_meta(counter_idx, metric, num_units, max_recs, scale, exact, dies, unit_domain, per_sm_divisor)
#   launches(kind, range_idx, kernel, samples, wall_us)  |  op_marks(sm_id, op_id, t_ns, pm0..pm3)
run.sql("SELECT unit_idx, SUM(val) AS cycles FROM units WHERE metric LIKE '%cycles_active%' GROUP BY unit_idx ORDER BY cycles DESC LIMIT 10")
run.sql("SELECT * FROM pc_sass LIMIT 10")
run.sql("SELECT p.role, p.pc_offset, p.stall, s.op, s.text, SUM(p.samples) n FROM pc_agg p LEFT JOIN sass s ON p.func=s.func AND p.pc_offset=s.pc_offset GROUP BY p.pc_offset, p.stall ORDER BY n DESC LIMIT 10")
```

### Optional Compiler Manifest (`--manifest plan.json`) & Device Op-Marks (`--op-marks`)

Argus hardcodes zero runtime structs. Pass any JSON with optional `ops` (`id, name, kind, t_start_ns, t_end_ns, pc_start, pc_end` + **any extra scalar compiler columns** such as `M, N, K, flops, n_mma`), `tensors` (`name, addr, size_bytes, role` + extra scalar columns), `floors` (1-row table of compiler byte/cycle floors such as `d_star_dag_bytes, l2_star_dag_bytes, persist_arena_bytes`), and `roles` (`[{name, pc_start, pc_end[, func]}]` — automatically populates `pc.role` and `pc_agg.role` in SQLite for warp-specialized cubins, where hardware `pc.warp` is the physical warp-slot ID rather than logical `SR_TID.X >> 5`). For single-launch persistent megakernels, emit 32-byte `ArgusOpMark` records with `argus_mark_op(ring, idx, op_id)` from `native/argus_pm.cuh` and pass `--op-marks marks.bin` to expose `op_marks(sm_id, op_id, t_ns, pm0, pm1, pm2, pm3)` directly in SQL.

> **Note on timing under CUPTI Range/PM:** Synchronous CUPTI range/LOPDATA counter teardown runs inside the launch callback before post-launch `cudaEventRecord` completes, which can inflate in-app `cudaEventElapsedTime` by hundreds of milliseconds (e.g., `600-1500 ms` on a `1 ms` kernel). Always read `launches.wall_us` or `samples.t_start_ns`/`t_end_ns` for launch duration during active profiling.

---

## Hardware-Verified Facts (Blackwell B200 `sm_100` & Hopper `sm_90`)

- **Per-unit `LOPDATA` XOR:** Bit-exact `sum(unit_values) == block_sum == CUPTI` verified on B200 across all 148 SMs (exact 160-slot GPC floorsweep mask `[18,20,12,20,18,20,20,20]`), 592 SMSPs, 148 L1TEX, 184 LTS L2 slices, and 64 DRAM subpartitions — both Range Profiler and PM Sampling.
- **Simultaneous capture:** CUPTI PC Sampling (`PM_AREA_PC_SAMPLER`) + RM SM-PM `%pm0..%pm7` (`PM_AREA_SMPC` only, `mode=pc+rm`) run simultaneously on the exact same B200 launch with zero sample loss. CUPTI PC Sampling + CUPTI PM Sampling contend on PMA channel 0 inside `libcupti` and should be run as sibling single-pass captures.
- **`%pm0..%pm7` scope:** Verified on B200 — `PM0..PM3` count the local SMSP; `PM4..PM7` count Bank B / SM.
- **`sm__cycles_elapsed.sum` & SMSP normalization (`unit_domain` / `per_sm_divisor`):** Included in the default `P=1` `range` list (74 TPCs on B200, `scale=2.0`, `unit_domain="tpc"`, `per_sm_divisor=1.0`; per-SM elapsed cycles = `max(val) / 2.0`, total SM-cycles = `sum(val)`). Range `sm__pipe_tensor_cycles_active.sum` counts per-SMSP (`592` units on B200 -> `unit_domain="smsp"`, `per_sm_divisor=4.0`, so `cMFU = (tc / per_sm_divisor) / sm__cycles_elapsed.sum`), while PM `sm__pipe_tensor_cycles_active_realtime.sum` counts per-SM (`148` units -> `unit_domain="sm"`, `per_sm_divisor=1.0`). Essential on Blackwell asynchronous `TCGEN05` (`UTCQMMA.2CTA`) kernels where warps sleep in `TRYWAIT` while Tensor Cores execute asynchronously in TMEM. Note: on sub-millisecond (`100-600 us`) persistent kernels, `sm__cycles_elapsed.sum` includes CUPTI AutoRange prologue/epilogue context-serialization idle clocks (`cupti_boundary_idle_cycles` in `run.floors()`, ~80-150 us on B200); use `cmfu_slowest_sm` (normalized by `active_cycles_max_sm`) for CUPTI-boundary-free end-to-end Cycle MFU.
- **Zero-materialization `pc_agg` streaming (`libargus_pma.so`):** `run.info()`, `run.topology()`, `run.pc_agg()`, and `run.sql("SELECT ... FROM pc_agg LEFT JOIN sass ...")` stream-aggregate raw `*_pma.bin` directly in C99 (`O(unique_rows)` RAM, `<0.2 s` on 50M+ samples) and defer materializing the raw per-sample `pc` array / SQLite table until `run.pc()` or a query referencing `FROM pc` / `JOIN pc` is actually executed (table aliases such as `FROM pc_agg pc` and `sqlite_master` / `PRAGMA table_info(pc)` never trigger raw `pc` materialization).
- **Cluster-stranding topology:** `run.topology()` reports both `num_sms_active` / `sms_per_gpc_active` (sampled SMs) and `num_sms_present` / `stranded_sms` (and `sms_per_gpc_present` / `stranded_per_gpc` when physical floorsweep is available from `units` or `manifest`), immediately exposing SMs stranded by `4CTA`/`8CTA` cluster packing.
- **L2 read, writeback, and TMA atomic/reduction metrics:**
  - Default strict `P=1` `range` includes **`lts__t_sectors_srcunit_tex_op_read.sum`** (pre-multicast L2 TEX/TMA reads, `× 32 B`; always preferred by `run.floors()["l2_star_ratio"]` whenever present, even at `mc_mode = 0` for `.cta_group::2` `2CTA` TMA multicast), **`lts__t_sectors_srcunit_tex_op_write.sum`** (L2 TEX/TMA store sectors for `UTMASTG`, `× 32 B`), and **`lts__t_sectors_srcunit_tex_op_red.sum`** (L2 TEX/TMA atomic/reduction sectors for `UTMAREDG.2D.ADD`, `× 32 B`), all 184 LTS slices per-unit exact in 1 pass. In `pm` sampling mode, the default `P=1` list includes `lts__t_sectors_srcunit_tex.sum`.
  - `l1tex__m_xbar2l1tex_read_bytes.sum` (148 SMs on B200, default `P=1` `range`) measures **post-fanout L1TEX ingress** (byte-exact for unicast without remote-die double-counting, but counts each multicast destination SM).
  - For **SMEM→XBAR TMA writeback port ceilings**, `l1tex__m_l1tex2xbar_write_bytes.sum` requires `P=2` alone (`P=3` alongside `l1tex__m_xbar2l1tex_read_bytes.sum`) on B200 due to L1TEX M-stage PM muxing, while default strict `P=1` `lts__t_sectors_srcunit_tex_op_write.sum + lts__t_sectors_srcunit_tex_op_red.sum` is verified byte-exact (`1.000x`, zero remote-die double counting on writes) and automatically populates `xbar_write_bytes`, `xbar_write_bytes_per_clk_sm`, and `xbar_total_bytes_per_clk_sm` in `run.floors()`. When `l1tex__m_l1tex2xbar_write_bytes.sum` (via `--allow-replay`) or `..._op_tma_st/red.sum` is present, `run.floors()` uses it directly.
  - **Strict `P=1` L2 eviction-priority miss/hit attribution (`@l2-miss`, `@l2-hit`, `@pm-l2`):** On GB100, each LTS slice's `lts__t_sectors*` tag-stage PM bank selects one lookup filter per pass (`all` vs `lookup_miss` vs `lookup_hit`), so combining total + miss or hit + miss requires `P=2`. Use `--metrics @l2-miss` (`14` metrics, strict `P=1` alongside SM/TC/L1TEX/DRAM) to attribute every L2 read miss across all 184 LTS slices into `evict_last` (`PERSISTING` window), `evict_normal` (set-associative conflict evictions), `evict_normal_demote`, and `evict_first` (streaming bypass), plus `lts__d_sectors_fill_device.sum` (per-slice HBM fills; `run.floors()["l2_miss_bytes"]["nvhbi_peer_fill_est_bytes"] = max(0, tex_op_read_total - dram_fill_device)` surfaces dual-die NV-HBI peer-L2 snoop fills satisfied with zero DRAM reads) — exact sector conservation `evict_last + evict_normal + evict_normal_demote + evict_first == lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum` verified live on B200. When `manifest['floors']['mc_mode'] >= 1` (multicast) and `lts__t_sectors_srcunit_tex_op_read.sum` is omitted (e.g. under `@l2-miss`/`@l2-hit`), `run.floors()` leaves `l2_star_ratio: None` while keeping `xbar_read_ratio` so post-multicast XBAR traffic is never mistaken for an L2 floor violation. Use `--metrics @l2-hit` (`13` metrics, strict `P=1`) for the symmetric eviction-priority hit breakdown, and `--mode pm --metrics @pm-l2` (`6` metrics, strict `P=1`) for 32 ns real-time TEX L2 hit-rate waveforms (`lts__average_t_sector_hit_rate_srcunit_tex_realtime.pct`).
  - `lts__t_sectors.sum` includes reads, writes, and atomics.

---

## Filing Telemetry Wishes & Issues (For Agents)

```bash
gh issue create -R Bankminer78/argus-core -l telemetry-wish \
  -t "Short title of missing signal or primitive" \
  -b "GPU/CUDA, what observation was missing, workaround used, minimal interface idea"
```

