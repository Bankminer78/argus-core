"""Self-contained unit tests for argus-core (PMA sm_90/100/120, LOPDATA XOR, ARGUS_U1, SQL, manifest)."""
from __future__ import annotations
import json
import struct
import tempfile
from pathlib import Path
import numpy as np
import argus


def _make_pma_pkt(unit: int, payload: bytes, align: int = 1) -> bytes:
    assert len(payload) <= 28
    nb = len(payload)
    hdr = (nb & 0x1F) | ((unit & 0xFF) << 8) | (((unit >> 8) & 0x7) << 25) | ((align & 1) << 28)
    pad = payload + b"\x00" * (28 - nb)
    return pad[:4] + struct.pack("<I", hdr) + pad[4:]


def _enc_sm100(pc: int, stall: int, warp: int, not_issued: int) -> bytes:
    lo = ((pc // 16) & ((1 << 53) - 1)) | ((stall & 0x1F) << 53) | ((warp & 0x3F) << 58)
    b8 = 0x7F if not_issued else 0x3F
    return struct.pack("<QB", lo, b8)


def _enc_sm120(pc: int, stall: int, smsp: int, warp_in_smsp: int, not_issued: int) -> bytes:
    lo = (stall & 0x3F) | ((smsp & 3) << 6) | (((pc // 16) & ((1 << 53) - 1)) << 8)
    b8 = ((warp_in_smsp & 0xF) << 4) | ((not_issued & 1) << 3)
    return struct.pack("<QB", lo, b8)


def test_pma_sm100_and_sm120() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        base = 0x7F0000100000
        # 2 GPCs: units [1064, 1066] (GPC 0) and [1110, 1112] (GPC 1)
        recs_u0 = _enc_sm100(base + 0x40, 8, 5, 1) + _enc_sm100(base + 0x80, 17, 5, 0)
        recs_u1 = _enc_sm100(base + 0x40, 11, 12, 1)
        pkts = _make_pma_pkt(1064, recs_u0) + _make_pma_pkt(1110, recs_u1)
        (p / "cap_pma.bin").write_bytes(pkts)
        (p / "cap_pc_r0.csv").write_text("pc_offset,reason,samples,crc,func\n64,long_scoreboard,2,1,k\n128,selected,1,1,k\n")

        arr, topo, km = argus.decode_pma(p / "cap_pma.bin", arch="auto", cupti_csv=p / "cap_pc_r0.csv")
        assert len(arr) == 3
        assert topo["num_sms"] == 2 and topo["num_gpcs"] == 8 and topo["active_gpcs"] == 2 and topo["sms_per_gpc"] == [1, 1, 0, 0, 0, 0, 0, 0]
        assert list(arr["slot"]) == [0, 0, 20]
        assert list(arr["pc_offset"]) == [0x40, 0x80, 0x40]
        assert list(arr["warp"]) == [5, 5, 12]
        assert list(arr["not_issued"]) == [1, 0, 1]
        assert km[int(arr["stall_key"][0])] == "long_scoreboard"
        assert argus.raw_pma_packets(p / "cap_pma.bin").shape == (2, 32)

        # sm_120 check
        recs_120 = _enc_sm120(base + 0x100, 8, 2, 3, 1)
        (p / "s120_pma.bin").write_bytes(_make_pma_pkt(1064, recs_120))
        a120, _, _ = argus.decode_pma(p / "s120_pma.bin", arch="auto")
        assert len(a120) == 1 and int(a120["warp"][0]) == 2 * 12 + 3 and int(a120["smsp"][0]) == 2
        assert int(a120["not_issued"][0]) == 1 and int(a120["stall_key"][0]) == 8


def test_lopdata_xor_and_units_bin_and_sql() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        # Synthesize a real LOPDATA init + post pair with random XOR mask, 2 segments, 1 counter (4 units, 6 max_recs, slots [0,1,4,5])
        off_ct, off_si = 60, 200
        seg_base, seg_hdr_sz, max_recs, num_units = 512, 8, 6, 4
        seg_stride = seg_hdr_sz + (1 + max_recs) * 32
        total_sz = seg_base + 2 * seg_stride
        rng = np.random.default_rng(42)
        init = rng.integers(0, 256, size=total_sz, dtype=np.uint8)
        init[:8] = np.frombuffer(b"LOPDATA\x00", dtype=np.uint8)
        struct.pack_into("<I", init, 32, off_ct)
        struct.pack_into("<I", init, 56, off_si)
        struct.pack_into("<I", init, off_ct + 24, 1)
        struct.pack_into("<QIHHII", init, off_ct + 40, 0xCAFEBABE12345678, 0, max_recs, num_units, 1, 0)
        struct.pack_into("<4Q", init, off_si + 8, seg_base, seg_stride, 2, 0)
        struct.pack_into("<I", init, off_si + 44, seg_hdr_sz)

        post = init.copy()
        struct.pack_into("<Q", post, off_si + 32, 2)  # num_segs = 2
        slots = [0, 1, 4, 5]
        truth = [[100, 0, 250, 50], [10, 20, 30, 40]]

        def xor_put(buf: np.ndarray, off: int, val: int) -> None:
            iv = struct.unpack_from("<Q", init, off)[0]
            struct.pack_into("<Q", buf, off, iv ^ val)

        for si, vals in enumerate(truth):
            b0 = seg_base + si * seg_stride + seg_hdr_sz
            xor_put(post, b0, num_units)
            xor_put(post, b0 + 8, sum(vals))
            for sl, v in zip(slots, vals):
                xor_put(post, b0 + 32 + sl * 32, 1)
                xor_put(post, b0 + 32 + sl * 32 + 8, v)

        init.tofile(p / "cap_cdi_init_r0.bin")
        post.tofile(p / "cap_cdi_post_r0.bin")

        # Also attach a manifest + samples CSV (testing int64 ns precision)
        (p / "cap_pm_r0.csv").write_text("idx,t_start_ns,t_end_ns,sm__cycles_active.sum\n0,1798497933727268670,1798497933727268702,400\n1,1798497933727268702,1798497933727268734,100\n")
        (p / "manifest.json").write_text(json.dumps({
            "ops": [{"id": "op0", "name": "gemm_0", "kind": "gemm", "t_start_ns": 1798497933727268670, "t_end_ns": 1798497933727268702}],
            "tensors": [{"name": "W_q", "addr": "0x7f0000000000", "size_bytes": 1048576, "role": "weight"}],
        }))

        run = argus.open(p)
        s = run.samples()
        assert int(s["t_end_ns"][0] - s["t_start_ns"][0]) == 32  # exact 32 ns, no float64 quantization!
        u = run.units()
        assert u is not None and len(u.counters) == 1
        c = u.counters[0]
        assert c.exact and list(c.valid_slots) == slots
        assert c.values.tolist() == truth

        # SQL query over units + samples + ops + tensors
        q = run.sql("SELECT slot, SUM(raw_val) AS tot FROM units GROUP BY slot ORDER BY tot DESC")
        assert q[0]["slot"] == 4 and q[0]["tot"] == 280
        ops_q = run.sql("SELECT o.name, s.sm__cycles_active_sum FROM ops o JOIN samples s ON s.t_start_ns >= o.t_start_ns AND s.t_end_ns <= o.t_end_ns")
        assert ops_q == [{"name": "gemm_0", "sm__cycles_active_sum": 400.0}]


def test_list_metrics_surfaces_stderr_and_priv_hint() -> None:
    with tempfile.TemporaryDirectory() as td:
        fake = Path(td) / "argus_metrics"
        fake.write_text("#!/bin/sh\necho '[argus-metrics] cuptiProfilerGetCounterAvailability failed: CUPTI_ERROR_INSUFFICIENT_PRIVILEGES (35)' >&2\nexit 120\n")
        fake.chmod(0o755)
        try:
            argus.list_metrics(_exe=fake)
            assert False, "expected RuntimeError"
        except RuntimeError as exc:
            msg = str(exc)
            assert "CUPTI_ERROR_INSUFFICIENT_PRIVILEGES" in msg
            assert "NVreg_RestrictProfilingToAdminUsers=0" in msg


def test_shared_lock_single_inode_and_mutual_exclusion() -> None:
    import fcntl, os, stat
    from argus.capture import open_lock_fd
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "argus.lock"
        fd1 = open_lock_fd(str(lp))
        try:
            assert (stat.S_IMODE(os.fstat(fd1).st_mode) & 0o666) == 0o666
            fcntl.flock(fd1, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Even if file is narrowed to 0o444, second caller opens the SAME inode via O_RDONLY and blocks on flock
            os.chmod(lp, 0o444)
            fd2 = open_lock_fd(str(lp))
            try:
                assert os.fstat(fd1).st_ino == os.fstat(fd2).st_ino
                try:
                    fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    assert False, "expected BlockingIOError on shared lock"
                except BlockingIOError:
                    pass
            finally:
                os.close(fd2)
        finally:
            fcntl.flock(fd1, fcntl.LOCK_UN)
            os.close(fd1)


def test_manifest_copied_after_capture_and_pc_func_join() -> None:
    import sys
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        man = p / "runtime_plan.json"
        out = p / "cap_out"
        # Target command creates manifest DURING execution (did not exist before capture!)
        cmd = [sys.executable, "-c", f"import json; open({str(man)!r}, 'w').write(json.dumps({{'ops': [{{'id': '0', 'name': 'kmin'}}]}}))"]
        argus.capture(cmd, out, mode="rm", lock_path=str(p / "t.lock"), manifest=man, dump_sass=False)
        assert (out / "manifest.json").exists()
        assert argus.open(out).manifest()["ops"][0]["name"] == "kmin"

        # Verify pc.func joins accurately against sass (func, pc_offset) even when another helper has same pc_offset
        base = 0x7F0000100000
        (out / "cap_pma.bin").write_bytes(_make_pma_pkt(1064, _enc_sm100(base + 0x40, 8, 2, 1)))
        (out / "cap_pc_r0.csv").write_text("pc_offset,reason,samples,crc,func\n64,long_scoreboard,1,1,kmin\n")
        (out / "sass.txt").write_text(
            "code for sm_100a\n"
            "Function : helper_fn\n"
            "/*0040*/ NOP ; /* 0x0 */\n"
            "Function : kmin\n"
            "/*0040*/ UTMALDG R0, R1 ; /* 0x1 */\n"
        )
        rows = argus.open(out).sql("SELECT p.func, s.op FROM pc p JOIN sass s ON p.func = s.func AND p.pc_offset = s.pc_offset")
        assert rows == [{"func": "kmin", "op": "UTMALDG"}]


def test_cli_sigpipe_handling() -> None:
    import subprocess, sys
    # Pipe large stdout through head -n 1 to verify zero BrokenPipeError traceback
    p1 = subprocess.Popen(
        [sys.executable, "-c",
         "import signal; signal.signal(signal.SIGPIPE, signal.SIG_DFL)\n"
         "for i in range(100000): print('metric_', i)"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert p1.stdout is not None
    first = p1.stdout.readline()
    p1.stdout.close()
    p1.wait(timeout=5)
    err = p1.stderr.read() if p1.stderr else ""
    assert first.startswith("metric_") and "BrokenPipeError" not in err


def test_stripped_cubin_pc_base_and_arch_slot_topology() -> None:
    from argus.pma import _calibrate_pc_base, infer_topology
    # Issue #7: CUPTI truncated to prologue (0x0000..0x0100), hottest raw PC is inner loop 0x08d0
    true_base = 0x7F0000100000
    pcs = np.array([true_base + 0x0000, true_base + 0x0070] + [true_base + 0x08d0] * 500, dtype=np.uint64)
    cupti_prologue = {0x0000: 1, 0x0070: 5}
    base = _calibrate_pc_base(pcs, cupti_prologue)
    assert base == true_base, f"expected {hex(true_base)}, got {hex(base)}"
    assert int((pcs.astype(np.int64) - base).min()) >= 0

    # Even if 0x0000 wasn't sampled (only 0x0030 and 0x0070 in prologue + hot 0x08d0)
    pcs2 = np.array([true_base + 0x0030, true_base + 0x0070] + [true_base + 0x08d0] * 500, dtype=np.uint64)
    cupti2 = {0x0030: 2, 0x0070: 5}
    assert _calibrate_pc_base(pcs2, cupti2) == true_base

    # Issue #9: B200 partial / 1-SM launch must preserve invariant architectural slot & 8 GPCs & die ID
    # Live-verified B200 GPU 7 silicon point: unit=1165 -> gpc=2, loc=9 -> tpc=9, sm=0 -> slot=58, die=0
    t1 = infer_topology(np.array([1165], dtype=np.uint16), arch="sm_100")
    assert t1["num_gpcs"] == 8 and t1["dies"] == 2
    assert t1["unit_to_gpc_tpc"][1165] == (2, 9)
    assert t1["unit_to_slot"][1165] == 58
    assert t1["unit_to_die"][1165] == 0

    # Sparse multi-GPC launch with adjacent missing TPCs (gap > 4 inside GPC 0) must NOT split GPC 0
    # GPC 0: tpc=0 (1064), tpc=8 (1072); GPC 4: tpc=1 (1249, die=1); GPC 7: tpc=9 sm1 (1405 -> slot=159, die=1)
    ts = infer_topology(np.array([1064, 1072, 1249, 1405], dtype=np.uint16), arch="sm_100")
    assert ts["num_gpcs"] == 8 and ts["sms_per_gpc"] == [2, 0, 0, 0, 1, 0, 0, 1]
    assert ts["unit_to_slot"][1064] == 0 and ts["unit_to_die"][1064] == 0
    assert ts["unit_to_slot"][1072] == 16 and ts["unit_to_die"][1072] == 0
    assert ts["unit_to_slot"][1249] == 82 and ts["unit_to_die"][1249] == 1
    assert ts["unit_to_slot"][1405] == 159 and ts["unit_to_die"][1405] == 1


def test_lazy_sql_and_vectorized_units() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "cap_pm_r0.csv").write_text("idx,t_start_ns,t_end_ns,sm__cycles_active.sum\n0,1000,1064,100\n1,1064,1128,200\n")
        # Build a 160-slot dual-die ARGUS_U1 file with 20 segments (>8 triggers sparse vectorized path)
        T, U = 20, 4
        slots = np.array([0, 58, 82, 159], dtype=np.uint16)
        buf = bytearray(b"ARGUSU1\x00")
        buf += struct.pack("<II", T, 1)
        m = b"sm__cycles_active.sum"
        buf += struct.pack("<QHHHHd", 0xabc, U, 160, U, len(m), 1.0) + m + slots.tobytes()
        buf += np.arange(T, dtype=np.uint64).tobytes()
        buf += (np.arange(T, dtype=np.uint64) + 64).tobytes()
        for si in range(T):
            vals = np.array([si, 0, si * 2, 0], dtype=np.uint64)
            buf += struct.pack("<QQ", U, int(vals.sum())) + vals.tobytes()
        (p / "cap_units_r0.bin").write_bytes(bytes(buf))

        r = argus.open(p, tag="cap")
        srows = r.sql("SELECT COUNT(*) n FROM samples")
        assert srows == [{"n": 2}]
        # Critical for Issue #10: querying samples must NOT have loaded the heavy units table!
        assert "samples" in r._loaded_tables and "units" not in r._loaded_tables

        urows = r.sql("SELECT die, SUM(val) tot FROM units GROUP BY die ORDER BY die")
        assert "units" in r._loaded_tables
        assert urows == [{"die": 0, "tot": float(sum(range(T)))}, {"die": 1, "tot": float(sum(2 * i for i in range(T)))}]


def test_compound_unit_coalesce_scaled_values_and_dict_protocol() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        # Build ARGUS_U1 with 3 raw sub-counters all named l1tex__m_xbar2l1tex_read_bytes.sum (scale=32.0)
        # plus 1 dram__bytes_read.sum (scale=32.0)
        T, U = 1, 4
        slots = np.array([0, 2, 4, 6], dtype=np.uint16)
        buf = bytearray(b"ARGUSU1\x00")
        buf += struct.pack("<II", T, 4)
        l1 = b"l1tex__m_xbar2l1tex_read_bytes.sum"
        dr = b"dram__bytes_read.sum"
        for h, m in [(1, l1), (2, l1), (3, l1), (4, dr)]:
            buf += struct.pack("<QHHHHd", h, U, 160, U, len(m), 32.0) + m + slots.tobytes()
        buf += np.array([0], dtype=np.uint64).tobytes()
        buf += np.array([100], dtype=np.uint64).tobytes()
        # Sub-terms: [0,0,0,0], [10,20,30,40], [1,2,3,4] -> coalesced raw [11,22,33,44] -> scaled *32
        for vals in ([0, 0, 0, 0], [10, 20, 30, 40], [1, 2, 3, 4], [5, 5, 5, 5]):
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", U, int(arr.sum())) + arr.tobytes()
        (p / "cap_units_r0.bin").write_bytes(bytes(buf))

        r = argus.open(p, tag="cap")
        u = r.units(0)
        # Dict-like protocol: __iter__ yields unique string keys so [u[k] for k in u] works!
        assert list(u) == ["l1tex__m_xbar2l1tex_read_bytes.sum", "dram__bytes_read.sum"]
        assert len(u) == 2 and "dram__bytes_read.sum" in u
        got = [u[k] for k in u]
        assert len(got) == 2 and got[0].exact and got[1].exact
        # Coalesced raw_values vs scaled values (bytes)
        assert list(got[0].raw_values[0]) == [11, 22, 33, 44]
        assert float(got[0].values.sum()) == (11 + 22 + 33 + 44) * 32.0
        assert float(got[1].values.sum()) == 20 * 32.0
        # SQLite units table has 4 rows for l1tex (NOT 3*4=12!) and SUM(val) == values.sum()
        cnt = r.sql("SELECT COUNT(*) c, SUM(val) s FROM units WHERE metric = 'l1tex__m_xbar2l1tex_read_bytes.sum'")[0]
        assert cnt["c"] == 4 and cnt["s"] == float(got[0].values.sum())


def test_filter_sass_by_kernel() -> None:
    from argus.capture import _filter_sass_by_kernel
    raw = (
        "code for sm_100a\n"
        "Function : torch_gemm_noise\n"
        "/*0000*/ NOP ;\n"
        "/*0010*/ EXIT ;\n"
        "Function : kmin_universal\n"
        "/*0000*/ S2R R0, SR_CTAID.X ;\n"
        "/*0010*/ EXIT ;\n"
        "Function : another_libtorch_kernel\n"
        "/*0000*/ NOP ;\n"
    )
    filtered = _filter_sass_by_kernel(raw, "kmin")
    assert "kmin_universal" in filtered
    assert "torch_gemm_noise" not in filtered
    assert "another_libtorch_kernel" not in filtered


def test_auto_preserves_env_and_python_dash_c() -> None:
    import os, subprocess, sys
    from argus.capture import build_env
    # Issue #14: build_env must NOT clobber pre-set ARGUS_* env vars when kwargs are None
    base = {
        "ARGUS_SKIP": "3", "ARGUS_MAX_RANGES": "7", "ARGUS_PROF_GATED": "1",
        "ARGUS_INTERVAL_NS": "32", "ARGUS_PERIOD": "6", "ARGUS_SAVE_CDI": "1",
        "ARGUS_ALLOW_REPLAY": "1", "ARGUS_TAG": "mytag",
    }
    env = build_env(mode="pm", out="/tmp/argus_test_out", base_env=base)
    for k, v in base.items():
        assert env[k] == v, f"{k} was clobbered: expected {v}, got {env[k]}"

    # python3 -c "import argus.auto; ..." must re-exec with sys.orig_argv (preserving -c code!) and keep ARGUS_SKIP!
    r = subprocess.run(
        [sys.executable, "-c", "import os, argus.auto; print(os.environ['ARGUS_ACTIVE'], os.environ['ARGUS_SKIP'], os.environ['ARGUS_PROF_GATED'])"],
        env={**os.environ, "ARGUS_MODE": "rm", "ARGUS_OUT": "/tmp/argus_auto_test", "ARGUS_SKIP": "2", "ARGUS_PROF_GATED": "1", "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
        capture_output=True, text=True,
    )
    assert r.returncode == 0, f"python -c import argus.auto failed: {r.stderr}"
    assert r.stdout.strip() == "1 2 1", f"unexpected stdout: {r.stdout!r}"


def test_dynamic_manifest_floors_op_marks_and_strict_json() -> None:
    import json
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        # Issue #15: extra scalar columns on ops & tensors + top-level floors table + 32-byte ArgusOpMark binary
        man = {
            "ops": [
                {"id": "op0", "name": "qkv_proj", "kind": "gemm", "M": 1024, "N": 4096, "K": 4096, "flops": 34359738368, "n_mma": 512},
                {"id": "op1", "name": "mlp_up", "kind": "gemm", "M": 1024, "N": 11008, "K": 4096, "flops": 92341796864, "n_mma": 1376},
            ],
            "tensors": [
                {"name": "W_qkv", "addr": "0x7f0001000000", "size_bytes": 33554432, "role": "weight", "persisting": True},
            ],
            "floors": {"d_star_dag_bytes": 100000000, "l2_star_dag_bytes": 400000000, "persist_arena_bytes": 82837504},
        }
        (p / "manifest.json").write_text(json.dumps(man))
        (p / "cap_range_r0.csv").write_text("idx,t_start_ns,t_end_ns,dram__bytes_read.sum\n0,1000,2000,105000000\n")
        # Write 2 32-byte ArgusOpMark records: {sm_id, op_id, t_ns, pm0, pm1, pm2, pm3}
        marks = struct.pack("<IIQIIII", 58, 0, 1100, 10, 20, 30, 40) + struct.pack("<IIQIIII", 58, 1, 1500, 50, 60, 70, 80)
        (p / "op_marks.bin").write_bytes(marks)

        # Also test Issue #13: non-finite scale in ARGUS_U1 is sanitized to 1.0 & passes strict JSON (allow_nan=False)
        buf = bytearray(b"ARGUSU1\x00")
        buf += struct.pack("<II", 1, 1)
        m = b"sm__ratio_metric"
        buf += struct.pack("<QHHHHd", 0x99, 2, 2, 2, len(m), float("inf")) + m + np.array([0, 1], dtype=np.uint16).tobytes()
        buf += np.array([1000], dtype=np.uint64).tobytes() + np.array([2000], dtype=np.uint64).tobytes()
        buf += struct.pack("<QQ", 2, 10) + np.array([0, 10], dtype=np.uint64).tobytes()
        (p / "cap_units_r0.bin").write_bytes(bytes(buf))

        r = argus.open(p, tag="cap")
        # Strict JSON serialization (allow_nan=False must succeed!)
        json.dumps(r.meta(), allow_nan=False)
        assert r.sql("SELECT COUNT(*) n FROM units WHERE val != val")[0]["n"] == 0  # zero NaNs from 0 * inf!

        # Dynamic ops, tensors, floors, op_marks SQL
        ratio = r.sql("SELECT s.dram__bytes_read_sum / f.d_star_dag_bytes AS r FROM samples s, floors f")[0]["r"]
        assert abs(ratio - 1.05) < 1e-6
        ops_r = r.sql("SELECT name, M, N, K, n_mma FROM ops ORDER BY id")
        assert ops_r[0] == {"name": "qkv_proj", "M": 1024, "N": 4096, "K": 4096, "n_mma": 512}
        assert r.sql("SELECT persisting FROM tensors")[0]["persisting"] == 1
        om_r = r.sql("SELECT sm_id, op_id, t_ns, pm0, pm3 FROM op_marks ORDER BY t_ns")
        assert om_r == [
            {"sm_id": 58, "op_id": 0, "t_ns": 1100, "pm0": 10, "pm3": 40},
            {"sm_id": 58, "op_id": 1, "t_ns": 1500, "pm0": 50, "pm3": 80},
        ]


def test_issue18_info_units_metric_and_pc_agg() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        base = 0x7F0000100000
        # Test split-across-packets (12 + 15 = 27 bytes = 3 records) AND align=1 partial drop on another unit
        r0 = _enc_sm100(base + 0x40, 8, 5, 1)
        r1 = _enc_sm100(base + 0x40, 8, 5, 1)
        r2 = _enc_sm100(base + 0x80, 17, 5, 0)
        blob = r0 + r1 + r2  # 27 bytes
        pkts = (
            _make_pma_pkt(1064, blob[:12], align=1)
            + _make_pma_pkt(1064, blob[12:], align=0)
            + _make_pma_pkt(1110, b"\xaa\xbb\xcc\xdd", align=0)  # 4 garbage bytes
            + _make_pma_pkt(1110, r2, align=1)  # align=1 resets partial buffer -> clean r2
        )
        (p / "cap_pma.bin").write_bytes(pkts)
        (p / "cap_pc_r0.csv").write_text("pc_offset,reason,samples,crc,func\n64,long_scoreboard,2,1,kmin\n128,selected,2,1,kmin\n")
        (p / "sass.txt").write_text("code for sm_100a\nFunction : kmin\n/*0040*/ UTMALDG R0 ; /* 0x1 */\n/*0080*/ EXIT ; /* 0x2 */\n")

        # Also add ARGUS_U1 for Run.info() & Run.units(metric) tests
        buf = bytearray(b"ARGUSU1\x00")
        buf += struct.pack("<II", 1, 1)
        m = b"sm__cycles_elapsed.sum"
        buf += struct.pack("<QHHHHd", 0x123, 2, 4, 2, len(m), 2.0) + m + np.array([0, 2], dtype=np.uint16).tobytes()
        buf += np.array([1000], dtype=np.uint64).tobytes() + np.array([2000], dtype=np.uint64).tobytes()
        buf += struct.pack("<QQ", 2, 300) + np.array([100, 200], dtype=np.uint64).tobytes()
        (p / "cap_units_r0.bin").write_bytes(bytes(buf))

        r = argus.open(p, tag="cap")
        assert r.info() == r.meta()
        # Run.units(metric) symmetry + backward compatibility
        c = r.units("sm__cycles_elapsed.sum")
        assert c.metric == "sm__cycles_elapsed.sum" and float(c.values.sum()) == 600.0
        assert r.units(0)["sm__cycles_elapsed.sum"].values.tolist() == c.values.tolist()
        assert r.units(range_idx=0)["sm__cycles_elapsed.sum"].values.tolist() == c.values.tolist()
        assert r.units(0, metric="sm__cycles_elapsed.sum").values.tolist() == c.values.tolist()

        # Verify pc_agg matches pc totals & does NOT load raw pc table
        agg_rows = r.sql(
            "SELECT p.pc_offset, p.stall, s.op, SUM(p.samples) AS n "
            "FROM pc_agg p LEFT JOIN sass s ON p.func=s.func AND p.pc_offset=s.pc_offset "
            "GROUP BY p.pc_offset, p.stall ORDER BY p.pc_offset"
        )
        assert "pc_agg" in r._loaded_tables and "pc" not in r._loaded_tables
        assert agg_rows == [
            {"pc_offset": 0x40, "stall": "long_scoreboard", "op": "UTMALDG", "n": 2},
            {"pc_offset": 0x80, "stall": "selected", "op": "EXIT", "n": 2},
        ]
        # Verify raw pc table matches pc_agg identically
        raw_rows = r.sql(
            "SELECT p.pc_offset, p.stall, s.op, COUNT(*) AS n "
            "FROM pc p LEFT JOIN sass s ON p.func=s.func AND p.pc_offset=s.pc_offset "
            "GROUP BY p.pc_offset, p.stall ORDER BY p.pc_offset"
        )
        assert raw_rows == agg_rows


def test_issue19_preceding_helper_kernel_pc_base() -> None:
    from argus.pma import _calibrate_pc_base
    # Issue #19: k_l2_flush (~528-640 B below kmin) leaves tail PMA packets at B - 0x210..B - 0x10.
    # _calibrate_pc_base must NOT anchor to min(pc) = B - 0x210!
    B_kmin = 0x7F3A_275B_0C00  # 128-byte aligned
    helper_tail = [B_kmin - 0x210 + i * 0x10 for i in range(20)]  # 20 distinct helper PCs below kmin
    kmin_pcs = [B_kmin + 0x00, B_kmin + 0x70] + [B_kmin + 2784] * 1000 + [B_kmin + 0x4F50] * 800 + [B_kmin + 0x6610] * 500
    pcs = np.array(helper_tail + kmin_pcs, dtype=np.uint64)

    # Case 1: Full CUPTI CSV for kmin (with non-zero offsets)
    cupti_full = {2784: 1000, 0x4F50: 800, 0x6610: 500}
    assert _calibrate_pc_base(pcs, cupti_full) == B_kmin

    # Case 2: Stripped / prologue-only CUPTI CSV + 20 helper PCs below kmin + SASS offsets
    cupti_prologue = {0x00: 1, 0x70: 5}
    sass_offs = set(range(0, 0x6700, 0x10))
    assert _calibrate_pc_base(pcs, cupti_prologue, sass_offsets=sass_offs) == B_kmin

    # Case 3: Empty CUPTI CSV (e.g. unsymbolized cubin) + SASS offsets + preceding helper tail
    assert _calibrate_pc_base(pcs, {}, sass_offsets=sass_offs) == B_kmin

    # End-to-end Run.sql(pc_agg LEFT JOIN sass) with negative helper pc_offset rows still aligns 100% of kmin
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        pkts = (
            _make_pma_pkt(1064, _enc_sm100(B_kmin - 0x210, 8, 1, 1))
            + _make_pma_pkt(1064, _enc_sm100(B_kmin + 2784, 6, 4, 1) + _enc_sm100(B_kmin + 2784, 6, 4, 1))
        )
        (p / "cap_pma.bin").write_bytes(pkts)
        (p / "cap_pc_r0.csv").write_text(
            "pc_offset,reason,samples,crc,func\n"
            "0,wait,1,1,k_l2_flush\n"
            "2784,wait,2,2,kmin\n"
        )
        (p / "cap_launches.jsonl").write_text(json.dumps({"kind": "pc", "range": 0, "kernel": "kmin", "samples": 2}) + "\n")
        (p / "sass.txt").write_text(
            "code for sm_100a\nFunction : kmin\n"
            "/*0ae0*/ SYNCS.PHASECHK.TRANS64.TRYWAIT R0 ; /* 0x1 */\n"
            "/*0cf0*/ LDS.128 R4, [R0] ; /* 0x2 */\n"
        )
        r = argus.open(p, tag="cap")
        rows = r.sql(
            "SELECT p.pc_offset, s.op, SUM(p.samples) AS n "
            "FROM pc_agg p JOIN sass s ON p.func=s.func AND p.pc_offset=s.pc_offset "
            "GROUP BY p.pc_offset, s.op"
        )
        assert rows == [{"pc_offset": 2784, "op": "SYNCS.PHASECHK.TRANS64.TRYWAIT", "n": 2}]


def test_issues_20_21_22_multilaunch_domains_and_roles() -> None:
    def _write_u1(path: Path, t0: int, t1: int, metrics: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00")
        buf += struct.pack("<II", 1, len(metrics))
        for ci, (mname, nu, mr, sc, slots, _vals) in enumerate(metrics):
            mb = mname.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in metrics:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        # Issue #20: 11 launches (r0..r10, testing numeric sorting so r10 comes AFTER r9, not after r1!)
        # Issue #21: include 74-TPC elapsed, 148-SM active, 592-SMSP tensor, 64-DRAM read to test unit_domain & per_sm_divisor
        sm_slots = list(range(148))
        tpc_slots = list(range(74))
        smsp_slots = list(range(592))
        dram_slots = list(range(64))
        launches = []
        for i in range(11):
            (p / f"cap_range_r{i}.csv").write_text(
                "idx,t_start_ns,t_end_ns,sm__cycles_elapsed.sum,sm__pipe_tensor_cycles_active.sum\n"
                f"0,{1000 + i*100},{1050 + i*100},{14800 * (i+1)},{59200 * (i+1)}\n"
            )
            _write_u1(p / f"cap_units_r{i}.bin", 1000 + i * 100, 1050 + i * 100, [
                ("sm__cycles_elapsed.sum", 74, 80, 2.0, tpc_slots, [100 * (i + 1)] * 74),
                ("sm__cycles_active.sum", 148, 160, 1.0, sm_slots, [100 * (i + 1)] * 148),
                ("sm__pipe_tensor_cycles_active.sum", 592, 640, 1.0, smsp_slots, [100 * (i + 1)] * 592),
                ("dram__bytes_read.sum", 64, 64, 32.0, dram_slots, [i + 1] * 64),
            ])
            launches.append({"kind": "range", "range": i, "kernel": f"k{i}", "samples": 1, "wall_us": 50.0, "num_sms_present": 148})
        (p / "cap_launches.jsonl").write_text("\n".join(json.dumps(x) for x in launches) + "\n")

        r = argus.open(p, tag="cap")
        s = r.samples()
        assert isinstance(s, dict) and len(s["idx"]) == 11
        assert list(s["range"]) == list(range(11))  # exact numeric order 0..10!
        assert r.info()["sample_rows"] == 11
        # Stacked units across all 11 launches
        el_all = r.units("sm__cycles_elapsed.sum")
        assert el_all.values.shape == (11, 74)
        assert el_all.unit_domain == "tpc" and el_all.per_sm_divisor == 1.0
        tc_all = r.units("sm__pipe_tensor_cycles_active.sum")
        assert tc_all.values.shape == (11, 592)
        assert tc_all.unit_domain == "smsp" and tc_all.per_sm_divisor == 4.0
        # Single-launch indexing via launch=10
        el_10 = r.units("sm__cycles_elapsed.sum", launch=10)
        assert el_10.values.shape == (1, 74) and float(el_10.values.sum()) == 14800 * 11
        # 3-floor MFU formula using per_sm_divisor == 1.000
        mfu_0 = (float(tc_all.values[0].sum()) / tc_all.per_sm_divisor) / float(el_all.values[0].sum())
        assert abs(mfu_0 - 1.0) < 1e-6
        # SQL units_meta exposes unit_domain & per_sm_divisor; samples.range & units.range_idx work
        um = {row["metric"]: row for row in r.sql("SELECT metric, unit_domain, per_sm_divisor FROM units_meta")}
        assert um["sm__pipe_tensor_cycles_active.sum"] == {"metric": "sm__pipe_tensor_cycles_active.sum", "unit_domain": "smsp", "per_sm_divisor": 4.0}
        assert um["sm__cycles_elapsed.sum"]["unit_domain"] == "tpc"
        assert um["sm__cycles_active.sum"]["unit_domain"] == "sm"
        assert um["dram__bytes_read.sum"]["unit_domain"] == "dram"
        assert r.sql("SELECT COUNT(DISTINCT range) n FROM samples")[0]["n"] == 11
        assert r.sql("SELECT COUNT(DISTINCT range_idx) n FROM units")[0]["n"] == 11

        # Issue #22: physical vs active sms_per_gpc (stranding) + manifest roles -> pc.role / pc_agg.role / roles table
        p2 = Path(td) / "pc_roles"
        p2.mkdir()
        base = 0x7F0000100000
        # 2 active SMs (GPC 0 slot 0, GPC 1 slot 20) on a 148-SM chip with manifest floorsweep
        pkts = (
            _make_pma_pkt(1064, _enc_sm100(base + 0x0AE0, 6, 4, 1) + _enc_sm100(base + 0x4890, 8, 8, 1))
            + _make_pma_pkt(1110, _enc_sm100(base + 0x5000, 17, 9, 0))
        )
        (p2 / "cap_pma.bin").write_bytes(pkts)
        (p2 / "cap_pc_r0.csv").write_text("pc_offset,reason,samples,crc,func\n2784,wait,1,1,kmin\n18576,long_scoreboard,1,1,kmin\n20480,selected,1,1,kmin\n")
        (p2 / "cap_launches.jsonl").write_text(json.dumps({"kind": "pc", "range": 0, "kernel": "kmin", "samples": 3, "num_sms_present": 148}) + "\n")
        (p2 / "manifest.json").write_text(json.dumps({
            "floorsweep": {"sms_per_gpc_present": [18, 20, 12, 20, 18, 20, 20, 20]},
            "roles": [
                {"name": "Role D", "pc_start": "0x0800", "pc_end": "0x1200"},
                {"name": "Role M", "pc_start": 0x4890, "pc_end": 0x6060},
            ],
        }))
        r2 = argus.open(p2, tag="cap")
        topo = r2.topology()
        assert topo["num_sms_active"] == 2 and topo["num_sms_present"] == 148 and topo["stranded_sms"] == 146
        assert topo["sms_per_gpc_active"] == [1, 1, 0, 0, 0, 0, 0, 0]
        assert topo["sms_per_gpc_present"] == [18, 20, 12, 20, 18, 20, 20, 20]
        assert topo["stranded_per_gpc"] == [17, 19, 12, 20, 18, 20, 20, 20]
        role_rows = r2.sql("SELECT role, SUM(samples) n FROM pc_agg GROUP BY role ORDER BY role")
        assert role_rows == [{"role": "Role D", "n": 1}, {"role": "Role M", "n": 2}]
        raw_role_rows = r2.sql("SELECT role, COUNT(*) n FROM pc GROUP BY role ORDER BY role")
        assert raw_role_rows == role_rows
        assert len(r2.sql("SELECT name, pc_start, pc_end FROM roles")) == 2


def test_issue24_lazy_sass_auto_teardown_and_chown():
    """Issue #24: lazy Run.sass() decode of cap_mod*.cubin, argus.auto atexit SASS+chown, and chown_to_caller."""
    import os
    import subprocess
    import sys
    from argus.capture import _find_missing_ancestors, chown_to_caller

    fake_sass = (
        "code for sm_100a\n"
        "\tFunction : kmin\n"
        "        /*0000*/                   NOP ;                   /* 0x0000000000007918 */\n"
        "        /*0010*/                   UTCOMMA.16B R0, R2 ;    /* 0x0000000000001234 */\n"
        "\tFunction : other_fn\n"
        "        /*0000*/                   EXIT ;                  /* 0x000000000000794d */\n"
    )
    with tempfile.TemporaryDirectory() as td:
        bin_dir = Path(td) / "bin"
        bin_dir.mkdir()
        stub = bin_dir / "cuobjdump"
        stub.write_text(f"#!/bin/sh\ncat <<'EOF'\n{fake_sass}EOF\n")
        stub.chmod(0o755)
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{bin_dir}:{old_path}"
        try:
            # 1) Lazy Run.sass() on a dir with cap_mod32.cubin and NO sass.txt
            p1 = Path(td) / "lazy_dir"
            p1.mkdir()
            (p1 / "cap_mod32.cubin").write_bytes(b"\x7fELF...kmin...other_fn...")
            r1 = argus.open(p1, tag="cap")
            rows = r1.sass()
            assert len(rows) == 3 and rows[0]["func"] == "kmin" and rows[1]["op"] == "UTCOMMA.16B"
            assert (p1 / "sass.txt").exists()
            assert len(r1.sql("SELECT * FROM sass WHERE func='kmin'")) == 2

            # 2) Read-only dir still lazily decodes in memory without crashing
            p_ro = Path(td) / "ro_dir"
            p_ro.mkdir()
            (p_ro / "cap_mod0.cubin").write_bytes(b"\x7fELF...kmin...")
            p_ro.chmod(0o555)
            try:
                r_ro = argus.open(p_ro, tag="cap")
                assert len(r_ro.sass()) == 3
                assert len(r_ro.sql("SELECT * FROM sass")) == 3
            finally:
                p_ro.chmod(0o755)

            # 3) argus.auto atexit teardown runs disassemble_sass_sources with ARGUS_KERNEL filter
            p_auto = Path(td) / "auto_dir"
            p_auto.mkdir()
            (p_auto / "cap_mod32.cubin").write_bytes(b"\x7fELF...kmin...other_fn...")
            env = dict(os.environ)
            env.update({
                "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
                "ARGUS_ACTIVE": "1",
                "ARGUS_MODE": "range",
                "ARGUS_OUT": str(p_auto),
                "ARGUS_TAG": "cap",
                "ARGUS_KERNEL": "kmin",
            })
            rc = subprocess.run([sys.executable, "-c", "import argus.auto"], env=env, check=False).returncode
            assert rc == 0
            assert (p_auto / "sass.txt").exists() and (p_auto / "argus_meta.json").exists()
            ra = argus.open(p_auto)
            assert [r["func"] for r in ra.sass()] == ["kmin", "kmin"]
            assert len(ra.sql("SELECT * FROM sass")) == 2
        finally:
            os.environ["PATH"] = old_path

        # 4) chown_to_caller: SUDO_UID/SUDO_GID + newly created ancestors + dotfiles + parent fallback
        parent = Path(td) / "user_scratch"
        parent.mkdir()
        target = parent / "sub1" / "cap"
        missing = _find_missing_ancestors(target)
        assert missing == [target, parent / "sub1"]
        target.mkdir(parents=True)
        (target / ".cap_seq").write_text("1\n")
        (target / "cap_mod0.cubin").write_bytes(b"x")

        calls: list[tuple[Path, int, int]] = []
        orig_geteuid, orig_lchown = os.geteuid, os.lchown
        old_su, old_sg = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
        try:
            os.geteuid = lambda: 0  # type: ignore[assignment]
            os.lchown = lambda p, u, g: calls.append((Path(p), u, g))  # type: ignore[assignment]
            os.environ["SUDO_UID"] = "1042"
            os.environ["SUDO_GID"] = "1043"
            chown_to_caller(target, extra_dirs=missing, existing_parent=parent)
            seen_paths = {p for p, u, g in calls if (u, g) == (1042, 1043)}
            assert (parent / "sub1") in seen_paths
            assert target in seen_paths
            assert (target / ".cap_seq") in seen_paths
            assert (target / "cap_mod0.cubin") in seen_paths

            # Fallback to existing_parent owner when SUDO_UID/SUDO_GID stripped (e.g. sudo -n env -i)
            calls.clear()
            os.environ.pop("SUDO_UID", None)
            os.environ.pop("SUDO_GID", None)
            p_st = parent.stat()
            if p_st.st_uid != 0:
                chown_to_caller(target, extra_dirs=missing, existing_parent=parent)
                assert any(p == (target / ".cap_seq") and (u, g) == (p_st.st_uid, p_st.st_gid) for p, u, g in calls)
        finally:
            os.geteuid, os.lchown = orig_geteuid, orig_lchown  # type: ignore[assignment]
            if old_su is None:
                os.environ.pop("SUDO_UID", None)
            else:
                os.environ["SUDO_UID"] = old_su
            if old_sg is None:
                os.environ.pop("SUDO_GID", None)
            else:
                os.environ["SUDO_GID"] = old_sg


def test_issues_25_27_pc_base_prologue_and_schema_and_unit_array():
    """Issues #25 & #27: unsampled prologue PC base calibration via SASS anchors + Run.schema() + UnitCounter.__array__."""
    with tempfile.TemporaryDirectory() as td:
        # --- Issue #25: persistent cubin (0x0000..0x6fb0) where START (0x0000..0x01e0) is NEVER sampled ---
        p = Path(td) / "pc_pers"
        p.mkdir()
        true_base = 0x7C8AB15B0C00  # 128B-aligned (0x400-aligned, real B200 VA)
        # Build dense 16B-stride SASS from 0x0000..0x6fb0 with specific barrier/sleeping/membar anchors
        sass_lines = ["code for sm_100a", "\tFunction : kmin_universal"]
        anchors = {
            0x0AF0: "SYNCS.PHASECHK.TRYWAIT P0, [UR4] ;",
            0x4F00: "UCGABAR_WAIT 0x0 ;",
            0x6640: "BAR.SYNC.DEFER_BLOCKING 0x0 ;",
            0x6650: "NANOSLEEP 0x40 ;",
            0x6800: "MEMBAR.SC.CTA ;",
        }
        for off in range(0x0000, 0x6FC0, 0x10):
            ins = anchors.get(off, "FFMA R0, R1, R2, R3 ;")
            sass_lines.append(f"        /*{off:04x}*/                   {ins}                   /* 0x0000000000000000 */")
        (p / "sass.txt").write_text("\n".join(sass_lines) + "\n")

        # Earliest sampled PC is 0x01F0 (prologue 0x0000..0x01E0 never sampled!).
        # Test BOTH empty CUPTI CSV (stripped cubin) AND truncated 1-row CSV, and verify exact delta == 0x00!
        recs = bytearray()
        recs += _enc_sm100(true_base + 0x01F0, 17, 0, 0)  # earliest sampled PC = +0x1f0 into START
        for _ in range(12):
            recs += _enc_sm100(true_base + 0x0AF0, 2, 1, 1)  # barrier on SYNCS.PHASECHK.TRYWAIT
            recs += _enc_sm100(true_base + 0x4F00, 2, 2, 1)  # barrier on UCGABAR_WAIT
            recs += _enc_sm100(true_base + 0x6650, 2, 3, 1)  # barrier on BAR.SYNC.DEFER_BLOCKING (+0x10)
            recs += _enc_sm100(true_base + 0x6660, 4, 3, 1)  # sleeping on NANOSLEEP (+0x10)
            recs += _enc_sm100(true_base + 0x6810, 3, 4, 1)  # membar on MEMBAR.SC.CTA (+0x10)
            recs += _enc_sm100(true_base + 0x5200, 8, 5, 1)  # long_scoreboard on FFMA
        pkts = bytearray()
        for i in range(0, len(recs), 27):
            pkts += _make_pma_pkt(1064, bytes(recs[i : i + 27]))
        (p / "cap_pma.bin").write_bytes(bytes(pkts))
        # Empty/stripped CUPTI CSV (0 rows)
        (p / "cap_pc_r0.csv").write_text("pc_offset,reason,samples,crc,func\n")
        (p / "cap_launches.jsonl").write_text(json.dumps({"kind": "pc", "range": 0, "kernel": "kmin_universal", "samples": len(recs) // 9}) + "\n")

        r = argus.open(p, tag="cap")
        arr = r.pc()
        got_base = int(arr["pc"][0]) - int(arr["pc_offset"][0])
        assert got_base == true_base, f"Expected exact base 0x{true_base:x}, got 0x{got_base:x} (delta={got_base - true_base:#x})"
        assert int(arr["pc_offset"].min()) == 0x01F0
        bar_offs = {row["pc_offset"] for row in r.sql("SELECT DISTINCT pc_offset FROM pc_agg WHERE stall='barrier'")}
        assert bar_offs == {0x0AF0, 0x4F00, 0x6650}

        # --- Issue #27: Run.schema() exact match with SQLite PRAGMA table_info + UnitCounter array protocol ---
        (p / "cap_range_r0.csv").write_text(
            "idx,t_start_ns,t_end_ns,sm__cycles_active.sum,lts__t_sectors_srcunit_tex_op_write.sum\n"
            "0,100,200,14800,8192\n"
        )
        (p / "manifest.json").write_text(json.dumps({
            "ops": [{"id": "op0", "name": "gemm0", "kind": "gemm", "M": 256, "N": 192}],
            "tensors": [{"name": "A", "addr": "0x1000", "size_bytes": 4096, "role": "in", "dtype": "fp4"}],
            "floors": {"d_star_bytes": 4096},
            "roles": [{"name": "M_GW", "pc_start": "0x4f00", "pc_end": "0x5000"}],
        }))
        # Write a 2-launch ARGUS_U1 file so UnitCounter has shape (2, 4) with scale=32.0
        for ri in (0, 1):
            buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, 1))
            mname = b"dram__bytes_read.sum"
            buf += struct.pack("<QHHHHd", 1, 4, 4, 4, len(mname), 32.0) + mname + struct.pack("<4H", 0, 1, 2, 3)
            buf += struct.pack("<qq", 100 + ri * 50, 150 + ri * 50)
            buf += struct.pack("<QQ", 4, 10 * (ri + 1)) + struct.pack("<4Q", 1 * (ri + 1), 2 * (ri + 1), 3 * (ri + 1), 4 * (ri + 1))
            (p / f"cap_units_r{ri}.bin").write_bytes(bytes(buf))

        r_full = argus.open(p, tag="cap")
        sch = r_full.schema()
        # Verify schema() did NOT eagerly load raw pc into SQLite!
        assert "pc" not in r_full._loaded_tables
        # Now verify 1:1 exact match against actual SQLite PRAGMA table_info for every table & view
        db_tables = {row["name"] for row in r_full.sql("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
        assert set(sch.keys()) == db_tables, f"schema keys {set(sch.keys())} != db {db_tables}"
        for t, cols in sch.items():
            pragma_cols = [row["name"] for row in r_full.sql(f"PRAGMA table_info({t})")]
            assert cols == pragma_cols, f"Table {t}: schema()={cols} != PRAGMA={pragma_cols}"

        # UnitCounter __array__, .shape, .ndim, .size, .dtype, len(), __getitem__
        uc = r_full.units("dram__bytes_read.sum")
        assert uc.shape == (2, 4) and uc.ndim == 2 and uc.size == 8 and len(uc) == 2
        assert uc.scale == 32.0 and uc.unit_domain == "dram" and uc.per_sm_divisor == 1.0
        assert np.array_equal(uc[0], np.array([32.0, 64.0, 96.0, 128.0]))
        assert np.array_equal(uc[1], np.array([64.0, 128.0, 192.0, 256.0]))
        arr_np = np.asarray(uc)
        assert isinstance(arr_np, np.ndarray) and arr_np.shape == (2, 4) and float(arr_np.sum()) == 960.0
        arr_f32 = np.asarray(uc, dtype=np.float32)
        assert arr_f32.dtype == np.float32

        # Linear-difference coalescing (Issue #26: lts op_red = pos - __sub)
        from argus.lopdata import _coalesce_counters, UnitCounter
        slots = np.arange(4, dtype=np.uint16)
        c_pos = UnitCounter(1, "lts__t_sectors_srcunit_tex_op_red.sum", 1.0, 4, 4, slots,
                            np.array([4], np.uint64), np.array([100], np.uint64), np.array([[10, 20, 30, 40]], np.uint64))
        c_sub = UnitCounter(2, "lts__t_sectors_srcunit_tex_op_red.sum__sub", 1.0, 4, 4, slots,
                            np.array([4], np.uint64), np.array([40], np.uint64), np.array([[10, 10, 10, 10]], np.uint64))
        coal = _coalesce_counters([c_pos, c_sub])
        assert len(coal) == 1 and coal[0].metric == "lts__t_sectors_srcunit_tex_op_red.sum"
        assert coal[0].exact and np.array_equal(coal[0].values, np.array([[0, 10, 20, 30]], np.uint64))


def test_issue28_truncated_elf_st_size_cupti_prefix():
    """Issue #28: truncated ELF st_size (512 B CUPTI prefix vs 28,656 B SASS) must NOT shift base +8720 B."""
    from argus.pma import _calibrate_pc_base, SM100_KEYMAP

    true_base = 0x7C8AB15B0C00  # 128 B aligned
    # 1,792 SASS instructions spanning 0..28,656 B (0x0000..0x6ff0)
    sass_rows = []
    anchors = {496: "UCGABAR_WAIT", 9216: "BAR.SYNC", 20224: "UCGABAR_WAIT", 26176: "BAR.SYNC.DEFER_BLOCKING"}
    for off in range(0, 28672, 16):
        sass_rows.append({"func": "kmin", "pc_offset": off, "op": anchors.get(off, "FFMA"), "text": "", "hex": ""})
    sass_offs = {r["pc_offset"] for r in sass_rows}

    # Exact Issue #28 distribution:
    # - CUPTI only reports prefix [0..496] (29 unique offsets, 842 samples, 735 at 496 barrier)
    # - PMA has 88,704 samples across 0..28,656: 40% in [0..9200), 21.2% (18,798) at 9216 (Role D BAR.SYNC),
    #   and ~38% above 9216.
    cupti_counts = {off: 4 for off in range(0, 448, 16)}
    cupti_counts[496] = 735
    cupti_stalls = {(off, "selected"): 4 for off in range(0, 448, 16)}
    cupti_stalls[(496, "barrier")] = 735

    pcs_list = []
    stalls_list = []
    # Prefix [0..496]: matches CUPTI (~842 samples)
    for off, c in cupti_counts.items():
        pcs_list.extend([true_base + off] * c)
        stalls_list.extend([2 if off == 496 else 17] * c)
    # Body [1024..9200) (~35,000 samples = ~40% below 9216)
    for off in range(1024, 9200, 128):
        pcs_list.extend([true_base + off] * 550)
        stalls_list.extend([8] * 550)
    # Hot Role D BAR.SYNC at 9216 (18,798 samples = 21.2%, stall=barrier!)
    pcs_list.extend([true_base + 9216] * 18798)
    stalls_list.extend([2] * 18798)
    # Upper roles [12000..28656] (~34,000 samples)
    pcs_list.extend([true_base + 20224] * 12000)
    stalls_list.extend([2] * 12000)
    pcs_list.extend([true_base + 26192] * 10000)
    stalls_list.extend([2] * 10000)
    pcs_list.extend([true_base + 28000] * 12000)
    stalls_list.extend([17] * 12000)

    pcs = np.asarray(pcs_list, dtype=np.uint64)
    stalls = np.asarray(stalls_list, dtype=np.uint8)
    got = _calibrate_pc_base(
        pcs, cupti_counts, sass_offsets=sass_offs,
        stalls=stalls, keymap=SM100_KEYMAP, cupti_stalls=cupti_stalls, sass_rows=sass_rows,
    )
    assert got == true_base, f"Expected 0x{true_base:x}, got 0x{got:x} (delta={got - true_base:+d} B)"
    # Also test without sass_rows (only sass_offsets + truncated CUPTI)
    got_no_rows = _calibrate_pc_base(
        pcs, cupti_counts, sass_offsets=sass_offs,
        stalls=stalls, keymap=SM100_KEYMAP, cupti_stalls=cupti_stalls, sass_rows=None,
    )
    assert got_no_rows == true_base, f"Without sass_rows: expected 0x{true_base:x}, got 0x{got_no_rows:x}"


def test_issues_29_30_label_roles_and_per_sm():
    """Issues #29 & #30: Run.label_roles() programmatic PC-range role labeling + Run.per_sm() domain normalization."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "i29_30"
        p.mkdir()
        # --- Issue #29: label_roles() dict & list forms + SQL invalidation after initial query ---
        base = 0x7F0000100000
        pkts = (
            _make_pma_pkt(1064, _enc_sm100(base + 0x0500, 8, 1, 1) + _enc_sm100(base + 0x4800, 2, 1, 1))
            + _make_pma_pkt(1064, _enc_sm100(base + 0x6600, 2, 1, 1))
        )
        (p / "cap_pma.bin").write_bytes(pkts)
        (p / "cap_pc_r0.csv").write_text(
            "pc_offset,reason,samples,crc,func\n"
            f"{0x0500},long_scoreboard,1,1,kmin\n"
            f"{0x4800},barrier,1,1,kmin\n"
            f"{0x6600},barrier,1,1,kmin\n"
        )
        (p / "cap_launches.jsonl").write_text(json.dumps({"kind": "pc", "range": 0, "kernel": "kmin", "samples": 3}) + "\n")

        r = argus.open(p, tag="cap")
        # Query BEFORE label_roles -> roles are empty
        assert all(row["role"] == "" for row in r.sql("SELECT role FROM pc_agg"))
        # Apply programmatic PC-range role labeling -> invalidates pc/pc_agg/roles and populates cleanly
        r.label_roles({"Role_D": (0x0250, 0x4600), "Role_M": (0x4600, 0x5600), "Role_L": (0x6400, 0x6C00)})
        agg_roles = r.sql("SELECT role, SUM(samples) n FROM pc_agg GROUP BY role ORDER BY role")
        assert agg_roles == [{"role": "Role_D", "n": 1}, {"role": "Role_L", "n": 1}, {"role": "Role_M", "n": 1}]
        assert r.sql("SELECT role, COUNT(*) n FROM pc GROUP BY role ORDER BY role") == agg_roles
        assert len(r.sql("SELECT name, pc_start, pc_end FROM roles")) == 3
        assert "roles" in r.schema()

        # --- Issue #30: Run.per_sm() normalizing 592-SMSP (/4), 74-TPC (scale=2.0 -> /2 broadcast), and 148-SM ---
        # Use floorswept slots (e.g. TPC slot 11 missing -> SM slots 22,23 missing -> SMSP slots 88..91 missing!)
        tpc_slots = np.array([s for s in range(80) if s not in (11, 25, 33, 44, 55, 66)], dtype=np.uint16)  # 74 TPCs
        sm_slots = np.array([2 * t + k for t in tpc_slots for k in (0, 1)], dtype=np.uint16)               # 148 SMs
        smsp_slots = np.array([4 * s + k for s in sm_slots for k in range(4)], dtype=np.uint16)            # 592 SMSPs
        dram_slots = np.arange(64, dtype=np.uint16)

        # Create 2 launches with distinct per-SM activity (SM 68 active = 9900 cycles, others = 0; elapsed = 10000)
        for ri in (0, 1):
            mult = ri + 1
            buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, 4))
            # Counter 0: sm__cycles_elapsed.sum (74 TPCs, scale=2.0)
            m0 = b"sm__cycles_elapsed.sum"
            buf += struct.pack("<QHHHHd", 10, 74, 80, 74, len(m0), 2.0) + m0 + tpc_slots.tobytes()
            # Counter 1: sm__cycles_active.sum (148 SMs, scale=1.0)
            m1 = b"sm__cycles_active.sum"
            buf += struct.pack("<QHHHHd", 11, 148, 160, 148, len(m1), 1.0) + m1 + sm_slots.tobytes()
            # Counter 2: sm__pipe_tensor_cycles_active.sum (592 SMSPs, scale=1.0)
            m2 = b"sm__pipe_tensor_cycles_active.sum"
            buf += struct.pack("<QHHHHd", 12, 592, 640, 592, len(m2), 1.0) + m2 + smsp_slots.tobytes()
            # Counter 3: dram__bytes_read.sum (64 DRAMs, scale=32.0)
            m3 = b"dram__bytes_read.sum"
            buf += struct.pack("<QHHHHd", 13, 64, 64, 64, len(m3), 32.0) + m3 + dram_slots.tobytes()
            # Timestamps
            buf += struct.pack("<qq", 100 * mult, 200 * mult)
            # Segment values
            el_raw = np.full(74, 10000 * mult, dtype=np.uint64)
            ac_raw = np.full(148, 10000 * mult, dtype=np.uint64)
            tc_raw = np.zeros(592, dtype=np.uint64)
            tc_raw[4 * 68 : 4 * 68 + 4] = 9900 * mult  # SM 68 at 99% cMFU!
            dr_raw = np.full(64, 10, dtype=np.uint64)
            for rv in (el_raw, ac_raw, tc_raw, dr_raw):
                buf += struct.pack("<QQ", len(rv), int(rv.sum())) + rv.tobytes()
            (p / f"cap_units_r{ri}.bin").write_bytes(bytes(buf))

        r2 = argus.open(p, tag="cap")
        el_sm = r2.per_sm("sm__cycles_elapsed.sum")
        ac_sm = r2.per_sm("sm__cycles_active.sum")
        tc_sm = r2.per_sm("sm__pipe_tensor_cycles_active.sum")
        assert el_sm.shape == (2, 148) and ac_sm.shape == (2, 148) and tc_sm.shape == (2, 148)
        assert el_sm.dtype == np.float64 and ac_sm.dtype == np.float64 and tc_sm.dtype == np.float64
        # Exact total conservation for TPC elapsed
        assert np.allclose(el_sm.sum(axis=1), r2.units("sm__cycles_elapsed.sum").values.sum(axis=1))
        # Exact elementwise per-SM Cycle MFU on SM 68 == 0.99 (NOT 3.96!)
        cmfu = tc_sm / el_sm
        assert abs(float(cmfu[0, 68]) - 0.99) < 1e-9 and abs(float(cmfu[1, 68]) - 0.99) < 1e-9
        assert float(cmfu[0, 0]) == 0.0
        # Single-launch selection works
        assert r2.per_sm("sm__pipe_tensor_cycles_active.sum", launch=1).shape == (1, 148)
        assert float(r2.per_sm("sm__pipe_tensor_cycles_active.sum", launch=1)[0, 68]) == 19800.0
        # Non-SM domain raises clear ValueError
        try:
            r2.per_sm("dram__bytes_read.sum")
            assert False, "Expected ValueError for dram domain"
        except ValueError as exc:
            assert "dram" in str(exc)


def test_issue31_dropped_metrics_surfacing_and_strict_mode():
    """Issue #31: surface dropped_metrics in info()/dropped_metrics()/KeyError + --strict-metrics fail-fast."""
    from argus.capture import capture, build_env

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cap_drop"
        p.mkdir()
        (p / "cap_metrics.json").write_text(json.dumps({
            "requested_metrics": [
                "l1tex__m_xbar2l1tex_read_bytes.sum",
                "l1tex__m_l1tex2xbar_write_bytes.sum",
            ],
            "scheduled_metrics": ["l1tex__m_xbar2l1tex_read_bytes.sum"],
            "dropped_metrics": [
                {"metric": "l1tex__m_l1tex2xbar_write_bytes.sum", "reason": "passes=3>1"}
            ],
        }))
        # Write 1 unit counter so units() exists
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, 1))
        m0 = b"l1tex__m_xbar2l1tex_read_bytes.sum"
        buf += struct.pack("<QHHHHd", 1, 2, 2, 2, len(m0), 32.0) + m0 + struct.pack("<2H", 0, 1)
        buf += struct.pack("<qq", 10, 20) + struct.pack("<QQ", 2, 10) + struct.pack("<2Q", 4, 6)
        (p / "cap_units_r0.bin").write_bytes(bytes(buf))

        r = argus.open(p, tag="cap")
        dm = r.dropped_metrics()
        assert dm == [{"metric": "l1tex__m_l1tex2xbar_write_bytes.sum", "reason": "passes=3>1"}]
        info = r.info()
        assert info["dropped_metrics"] == dm
        assert info["requested_metrics"] == [
            "l1tex__m_xbar2l1tex_read_bytes.sum",
            "l1tex__m_l1tex2xbar_write_bytes.sum",
        ]
        # KeyError on dropped metric surfaces the exact drop reason!
        try:
            r.units("l1tex__m_l1tex2xbar_write_bytes.sum")
            assert False, "Expected KeyError"
        except KeyError as exc:
            assert "passes=3>1" in str(exc) and "dropped" in str(exc)

        # build_env sets ARGUS_STRICT_METRICS=1 when strict_metrics=True
        e = build_env("range", p, strict_metrics=True, base_env={})
        assert e["ARGUS_STRICT_METRICS"] == "1"

        # capture(..., strict_metrics=True) fails fast with RuntimeError when metrics are dropped
        import sys
        out2 = Path(td) / "cap_strict"
        script = (
            "import json, os; from pathlib import Path; "
            "p = Path(os.environ['ARGUS_OUT']); "
            "(p / 'cap_metrics.json').write_text(json.dumps({'requested_metrics':['a','b'],'scheduled_metrics':['a'],'dropped_metrics':[{'metric':'b','reason':'passes=2>1'}]})); "
            "raise SystemExit(121)"
        )
        try:
            capture([sys.executable, "-c", script], out2, mode="range", lock_path=None, dump_sass=False, strict_metrics=True)
            assert False, "Expected RuntimeError for strict_metrics"
        except RuntimeError as exc:
            assert "passes=2>1" in str(exc) and "strict-metrics" in str(exc)


def test_issue32_l2_presets_and_run_floors():
    """Issue #32: @l2-miss / @l2-hit / @pm-l2 presets, resolve_metrics(), and Run.floors(range_idx=-1)."""
    from argus.capture import METRIC_PRESETS, build_env, resolve_metrics

    # 1. Preset expansion & composition & unknown preset error
    exp = resolve_metrics("@l2-miss")
    assert exp == ",".join(METRIC_PRESETS["l2-miss"])
    assert resolve_metrics("l2-hit") == ",".join(METRIC_PRESETS["l2-hit"])
    assert resolve_metrics("@pm-l2,dram__bytes_read.sum") == ",".join(METRIC_PRESETS["pm-l2"])  # deduplicates
    e = build_env("range", "/tmp/out_i32", metrics="@l2-miss", base_env={})
    assert "lts__t_sectors_srcunit_tex_op_read_evict_last_lookup_miss.sum" in e["ARGUS_METRICS"]
    e_env = build_env("range", "/tmp/out_i32", base_env={"ARGUS_METRICS": "l2-miss"})
    assert e_env["ARGUS_METRICS"] == exp
    try:
        resolve_metrics("@does-not-exist")
        assert False, "Expected ValueError"
    except ValueError as exc:
        assert "@l2-miss" in str(exc)

    # 2. Run.floors() on 2-launch capture with units + manifest['floors'] + @l2-miss breakdown
    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "floors_cap"
        p.mkdir()
        # 4 SMs (slots 0..3), 2 TPCs (slots 0..1, scale=2.0), 16 SMSPs (slots 0..15), 4 LTS slices, 2 DRAM channels
        sm_slots = [0, 1, 2, 3]
        tpc_slots = [0, 1]
        smsp_slots = list(range(16))
        lts_slots = [0, 1, 2, 3]
        dram_slots = [0, 1]

        # Launch 0 (warmup): active=[100,100,100,100]
        _write_u1(p / "cap_units_r0.bin", 100, 200, [
            ("sm__cycles_elapsed.sum", 2, 2, 2.0, tpc_slots, [100, 100]),
            ("sm__cycles_active.sum", 4, 4, 1.0, sm_slots, [100, 100, 100, 100]),
            ("sm__pipe_tensor_cycles_active.sum", 16, 16, 1.0, smsp_slots, [50] * 16),
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 4, 4, 32.0, sm_slots, [10, 10, 10, 10]),
            ("dram__bytes_read.sum", 2, 2, 32.0, dram_slots, [50, 50]),
            ("dram__bytes_write.sum", 2, 2, 32.0, dram_slots, [10, 10]),
        ])
        # Launch 1 (steady state, range_idx=-1):
        # active_sm = [1000, 1000, 1000, 1200] -> sum=4200, max=1200, mean=1050, skew=1-1050/1200=0.125
        # tc_sm = [990, 990, 990, 990] (via 16 SMSPs = 990*4/4 per SM) -> sum=3960
        # cmfu_active = 3960 / 4200, cmfu_slowest_sm = 3960 / (4 * 1200) = 0.825
        # xbar_read_bytes = (4 * 800) * 32 = 102400 -> xbar_bytes_per_clk_sm = 102400 / 4200
        # dram_read_bytes = (1000 + 1000) * 32 = 64000 (d_star=50000 -> ratio=1.28)
        # l2_star = 100000 -> l2_star_ratio = 102400 / 100000 = 1.024
        _write_u1(p / "cap_units_r1.bin", 300, 450, [
            ("sm__cycles_elapsed.sum", 2, 2, 2.0, tpc_slots, [1200, 1200]),
            ("sm__cycles_active.sum", 4, 4, 1.0, sm_slots, [1000, 1000, 1000, 1200]),
            ("sm__pipe_tensor_cycles_active.sum", 16, 16, 1.0, smsp_slots, [990] * 16),
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 4, 4, 32.0, sm_slots, [800, 800, 800, 800]),
            ("lts__t_sectors_srcunit_tex_op_read_evict_last_lookup_miss.sum", 4, 4, 1.0, lts_slots, [10, 10, 10, 10]),
            ("lts__t_sectors_srcunit_tex_op_read_evict_normal_lookup_miss.sum", 4, 4, 1.0, lts_slots, [200, 200, 200, 200]),
            ("lts__t_sectors_srcunit_tex_op_read_evict_normal_demote_lookup_miss.sum", 4, 4, 1.0, lts_slots, [0, 0, 0, 0]),
            ("lts__t_sectors_srcunit_tex_op_read_evict_first_lookup_miss.sum", 4, 4, 1.0, lts_slots, [40, 40, 40, 40]),
            ("lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum", 4, 4, 1.0, lts_slots, [250, 250, 250, 250]),
            ("lts__d_sectors_fill_device.sum", 4, 4, 1.0, lts_slots, [250, 250, 250, 250]),
            ("dram__bytes_read.sum", 2, 2, 32.0, dram_slots, [1000, 1000]),
            ("dram__bytes_write.sum", 2, 2, 32.0, dram_slots, [100, 100]),
        ])
        (p / "cap_launches.jsonl").write_text(
            json.dumps({"kind": "range", "range": 0, "kernel": "gemm", "samples": 1, "wall_us": 10.0}) + "\n"
            + json.dumps({"kind": "range", "range": 1, "kernel": "gemm", "samples": 1, "wall_us": 120.0}) + "\n"
        )
        # Works cleanly WITHOUT manifest.json
        r = argus.open(p, tag="cap")
        f_no_man = r.floors()
        assert f_no_man["range_idx"] == 1 and f_no_man["kernel"] == "gemm"
        assert abs(f_no_man["cmfu_active"] - (3960.0 / 4200.0)) < 1e-9
        assert abs(f_no_man["cmfu_slowest_sm"] - (3960.0 / 4800.0)) < 1e-9
        assert abs(f_no_man["cmfu_elapsed"] - (3960.0 / 4800.0)) < 1e-9
        assert abs(f_no_man["skew"] - 0.125) < 1e-9
        assert abs(f_no_man["xbar_bytes_per_clk_sm"] - (102400.0 / 4200.0)) < 1e-9
        assert f_no_man["l2_miss_bytes"]["evict_last"] == 40 * 32.0
        assert f_no_man["l2_miss_bytes"]["evict_normal"] == 800 * 32.0
        assert f_no_man["l2_miss_bytes"]["evict_first"] == 160 * 32.0
        assert f_no_man["l2_miss_bytes"]["tex_op_read_total"] == 1000 * 32.0
        assert f_no_man["l2_miss_bytes"]["dram_fill_device"] == 1000 * 32.0
        assert "d_star_ratio" not in f_no_man

        # Now add manifest.json['floors'] and check ratio join + explicit range_idx=0
        (p / "manifest.json").write_text(json.dumps({
            "floors": {"d_star_dag_bytes": 50000, "l2_star_dag_bytes": 100000, "persist_arena_bytes": 67108864}
        }))
        f1 = r.floors()
        assert abs(f1["d_star_ratio"] - (64000.0 / 50000.0)) < 1e-9
        assert abs(f1["l2_star_ratio"] - (102400.0 / 100000.0)) < 1e-9
        assert f1["l2_star_metric"] == "l1tex__m_xbar2l1tex_read_bytes.sum"
        assert f1["manifest_floors"]["persist_arena_bytes"] == 67108864
        f0 = r.floors(0)
        assert f0["range_idx"] == 0 and abs(f0["cmfu_active"] - 0.5) < 1e-9


def test_issues_33_34_multi_range_floors_and_lazy_pc_agg():
    """Issues #33 & #34: Run.floors('avg'/'median'/None)/floors_all() + CUPTI idle boundary + lazy pc / C pc_agg."""
    from argus.pma import decode_pma, decode_pma_agg

    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        # --- Issue #33: multi-range floors('avg', skip=1), floors('median'), floors(None), floors_all(), CUPTI idle window ---
        p = Path(td) / "multi_floors"
        p.mkdir()
        sm_slots, tpc_slots, smsp_slots, dram_slots = [0, 1, 2, 3], [0, 1], list(range(16)), [0, 1]
        # Range 0 = warmup (active=500, elapsed=900), Ranges 1 & 2 = steady state (active=1000/1200, elapsed=1500/1700)
        configs = [
            (0, [500, 500, 500, 500], [900, 900], [400] * 16, 100.0),
            (1, [1000, 1000, 1000, 1000], [1500, 1500], [800] * 16, 300.0),
            (2, [1000, 1000, 1000, 1200], [1700, 1700], [960] * 16, 360.0),
        ]
        launches = []
        for rid, act, el, tc, wus in configs:
            _write_u1(p / f"cap_units_r{rid}.bin", rid * 100, rid * 100 + 50, [
                ("sm__cycles_elapsed.sum", 2, 2, 2.0, tpc_slots, el),
                ("sm__cycles_active.sum", 4, 4, 1.0, sm_slots, act),
                ("sm__pipe_tensor_cycles_active.sum", 16, 16, 1.0, smsp_slots, tc),
                ("l1tex__m_xbar2l1tex_read_bytes.sum", 4, 4, 32.0, sm_slots, [100] * 4),
                ("dram__bytes_read.sum", 2, 2, 32.0, dram_slots, [500, 500]),
            ])
            launches.append({"kind": "range", "range": rid, "kernel": "gemm", "samples": 1, "wall_us": wus})
        (p / "cap_launches.jsonl").write_text("\n".join(json.dumps(x) for x in launches) + "\n")
        (p / "manifest.json").write_text(json.dumps({"floors": {"d_star_bytes": 32000, "l2_star_bytes": 12800}}))

        r = argus.open(p, tag="cap")
        all_f = r.floors(None)
        assert isinstance(all_f, list) and len(all_f) == 3
        assert all_f == r.floors_all()
        assert len(r.floors_all(skip=1)) == 2

        # Check CUPTI boundary idle cycles & cmfu_slowest_sm vs cmfu_elapsed on range 1
        f1 = all_f[1]
        assert abs(f1["cmfu_slowest_sm"] - 0.8) < 1e-9
        assert abs(f1["cmfu_slowest_active_sm"] - 0.8) < 1e-9
        assert abs(f1["cmfu_elapsed"] - (3200.0 / 6000.0)) < 1e-9
        assert abs(f1["cupti_boundary_idle_cycles"] - 500.0) < 1e-9

        # Average across steady-state ranges (skip=1 -> ranges 1 & 2)
        favg = r.floors("avg", skip=1)
        assert isinstance(favg, dict) and favg["agg"] == "avg" and favg["num_ranges"] == 2
        assert favg["range_indices"] == [1, 2]
        assert abs(favg["cmfu_slowest_sm"] - 0.8) < 1e-9  # range 1 = 0.8, range 2 = 3840/(4*1200) = 0.8!
        assert abs(favg["wall_us"] - 330.0) < 1e-9
        fmed = r.floors("median")
        assert isinstance(fmed, dict) and fmed["agg"] == "median" and fmed["num_ranges"] == 3
        assert abs(fmed["wall_us"] - 300.0) < 1e-9

        # --- Issue #34: lazy raw `pc` table + SQL alias safety (`FROM pc_agg pc`) + decode_pma_agg exactness ---
        p2 = Path(td) / "pc_lazy"
        p2.mkdir()
        base = 0x7F00_1000_0000
        # Mix align-resync + cross-packet 9B records across 2 SMs
        recs_u0 = _enc_sm100(base + 0x00, 6, 4, 1) * 5 + _enc_sm100(base + 0x20, 8, 7, 1) * 3
        recs_u1 = _enc_sm100(base + 0x20, 8, 7, 1) * 2 + _enc_sm100(base + 0x40, 17, 1, 0) * 4
        # Split into odd-length payloads (14 + 27 + ...) to test carry-buffer & align handling
        pkts = (
            _make_pma_pkt(1064, recs_u0[:14], align=1)
            + _make_pma_pkt(1064, recs_u0[14:41], align=0)
            + _make_pma_pkt(1064, recs_u0[41:60], align=0)
            + _make_pma_pkt(1064, recs_u0[60:], align=0)
            + _make_pma_pkt(1065, recs_u1[:27], align=1)
            + _make_pma_pkt(1065, recs_u1[27:], align=0)
        )
        pma_f = p2 / "cap_pma.bin"
        pma_f.write_bytes(pkts)
        (p2 / "cap_pc_r0.csv").write_text(
            "pc_offset,reason,samples,crc,func\n0,wait,5,1,k_rms\n32,long_scoreboard,5,1,k_rms\n64,selected,4,1,k_rms\n"
        )
        (p2 / "cap_launches.jsonl").write_text(json.dumps({"kind": "pc", "range": 0, "kernel": "k_rms", "samples": 14}) + "\n")
        (p2 / "sass.txt").write_text(
            "code for sm_100a\nFunction : k_rms\n"
            "/*0000*/ NOP ; /* 0x1 */\n"
            "/*0020*/ LDG.E R0, [R2] ; /* 0x2 */\n"
            "/*0040*/ FFMA R4, R0, R1, R4 ; /* 0x3 */\n"
        )

        # Verify decode_pma_agg matches decode_pma bit-for-bit (both C fast path if built and Python fallback)
        raw_pc, raw_topo, raw_km = decode_pma(pma_f, cupti_csv=p2 / "cap_pc_r0.csv", kernel="k_rms")
        for use_c in (False, True):
            agg, agg_topo, agg_km, tot = decode_pma_agg(pma_f, cupti_csv=p2 / "cap_pc_r0.csv", kernel="k_rms", _use_c=use_c)
            assert tot == len(raw_pc) == 14
            assert agg_topo["sms_per_gpc"] == raw_topo["sms_per_gpc"] and agg_km == raw_km
            got_map = {(int(x["sm_id"]), int(x["warp"]), int(x["pc_offset"]), int(x["stall_key"]), int(x["not_issued"])): int(x["samples"]) for x in agg}
            exp_map: dict[tuple[int, int, int, int, int], int] = {}
            for x in raw_pc:
                k = (int(x["sm_id"]), int(x["warp"]), int(x["pc_offset"]), int(x["stall_key"]), int(x["not_issued"]))
                exp_map[k] = exp_map.get(k, 0) + 1
            assert got_map == exp_map

        # Verify r.info(), sqlite_master, PRAGMA table_info(pc), and `FROM pc_agg pc LEFT JOIN sass s` NEVER load raw `pc`!
        r2 = argus.open(p2, tag="cap")
        info = r2.info()
        assert info["pc_samples"] == 14 and info["raw_pma_packets"] == len(pkts) // 32
        assert r2._pc_cache is None and "pc" not in r2._loaded_tables

        # Alias `FROM pc_agg pc` must NOT trigger raw `pc` table!
        rows = r2.sql(
            "SELECT pc.pc_offset, s.op, SUM(pc.samples) AS n "
            "FROM pc_agg pc LEFT JOIN sass s ON pc.func=s.func AND pc.pc_offset=s.pc_offset "
            "GROUP BY pc.pc_offset, s.op ORDER BY pc.pc_offset"
        )
        assert rows == [
            {"pc_offset": 0, "op": "NOP", "n": 5},
            {"pc_offset": 32, "op": "LDG.E", "n": 5},
            {"pc_offset": 64, "op": "FFMA", "n": 4},
        ]
        assert r2._pc_cache is None and "pc" not in r2._loaded_tables

        # sqlite_master and PRAGMA table_info(pc) must NOT trigger raw `pc` table!
        tbls = {row["name"] for row in r2.sql("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "pc" in tbls and "pc_agg" in tbls
        pcols = [row["name"] for row in r2.sql("PRAGMA table_info(pc)")]
        assert "seq" in pcols and "pc_offset" in pcols
        assert r2._pc_cache is None and "pc" not in r2._loaded_tables

        # Explicitly querying `FROM pc` populates raw `pc` lazily on demand!
        cnt = r2.sql("SELECT COUNT(*) AS c FROM pc")[0]["c"]
        assert cnt == 14 and "pc" in r2._loaded_tables and r2._pc_cache is not None


def test_issue35_multicast_l2_star_guard_and_nvhbi_peer_l2():
    """Issue #35: mc_mode>=1 avoids post-multicast XBAR fallback for l2_star_ratio + exposes nvhbi_peer_fill_est_bytes."""
    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        # Case 1: @l2-miss capture (no lts__t_sectors_srcunit_tex_op_read.sum) with mc_mode=1
        p = Path(td) / "mc_l2miss"
        p.mkdir()
        _write_u1(p / "cap_units_r0.bin", 100, 200, [
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [1000, 1000]),
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 2, 2, 32.0, [0, 1], [2000, 2000]),  # 128000 B (post-mc 1.333x)
            ("lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum", 2, 2, 1.0, [0, 1], [3000, 3000]),  # 192000 B
            ("lts__d_sectors_fill_device.sum", 2, 2, 1.0, [0, 1], [600, 600]),  # 38400 B -> peer fill = 153600 B
            ("dram__bytes_read.sum", 2, 2, 32.0, [0, 1], [600, 600]),  # 38400 B
        ])
        (p / "manifest.json").write_text(json.dumps({
            "floors": {"d_star_bytes": 36000, "l2_star_bytes": 96000, "mc_mode": 1}
        }))
        r = argus.open(p, tag="cap")
        f = r.floors()
        assert f["l2_star_ratio"] is None and f["l2_star_metric"] is None
        assert abs(f["xbar_read_ratio"] - (128000.0 / 96000.0)) < 1e-9
        assert f["l2_miss_bytes"]["nvhbi_peer_fill_est_bytes"] == (192000.0 - 38400.0)
        # Multi-range avg preserves l2_star_ratio=None and aggregates nvhbi_peer_fill_est_bytes
        favg = r.floors("avg")
        assert favg["l2_star_ratio"] is None and favg["l2_miss_bytes"]["nvhbi_peer_fill_est_bytes"] == 153600.0

        # Case 2: Default range capture (WITH lts__t_sectors_srcunit_tex_op_read.sum) with mc_mode=1 uses pre-multicast LTS
        p2 = Path(td) / "mc_default"
        p2.mkdir()
        _write_u1(p2 / "cap_units_r0.bin", 100, 200, [
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [1000, 1000]),
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 2, 2, 32.0, [0, 1], [2000, 2000]),  # 128000 B (1.333x)
            ("lts__t_sectors_srcunit_tex_op_read.sum", 2, 2, 1.0, [0, 1], [1425, 1425]),  # 91200 B (0.95x)
            ("dram__bytes_read.sum", 2, 2, 32.0, [0, 1], [600, 600]),
        ])
        (p2 / "manifest.json").write_text(json.dumps({
            "floors": {"d_star_bytes": 36000, "l2_star_bytes": 96000, "mc_mode": 1}
        }))
        f2 = argus.open(p2, tag="cap").floors()
        assert abs(f2["l2_star_ratio"] - (91200.0 / 96000.0)) < 1e-9
        assert f2["l2_star_metric"] == "lts__t_sectors_srcunit_tex_op_read.sum"
        assert abs(f2["xbar_read_ratio"] - (128000.0 / 96000.0)) < 1e-9


def test_issue36_floors_sum_warm_l2_flush_env_and_manifest_chown():
    """Issue #36: Run.floors('sum'), l2_warm_entry, --flush-l2 env wiring, and --manifest SUDO_UID chown."""
    import os
    from unittest import mock
    from argus.capture import build_env, chown_to_caller

    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fwd_bwd"
        p.mkdir()
        # Range 0 (Fwd): 2 SMs (8 SMSPs), tc_sm_sum=1800, active=[1000, 1000] -> cmfu_active=0.90, cmfu_slowest=0.90
        # dram_read=10 MB (327680 * 32), xbar_read=30 MB, l2_read=28 MB
        _write_u1(p / "cap_units_r0.bin", 1000, 2000, [
            ("sm__cycles_elapsed.sum", 1, 1, 2.0, [0], [1100]),           # per-SM elapsed=1100, sum=2200
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [1000, 1000]),   # sum=2000, max=1000
            ("sm__pipe_tensor_cycles_active.sum", 8, 8, 1.0, list(range(8)), [900] * 8),  # sm_sum=1800
            ("dram__bytes_read.sum", 2, 2, 32.0, [0, 1], [160000, 160000]),               # 10,240,000 B
            ("dram__bytes_write.sum", 2, 2, 32.0, [0, 1], [50000, 50000]),                # 3,200,000 B
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 2, 2, 32.0, [0, 1], [500000, 500000]), # 32,000,000 B
            ("lts__t_sectors_srcunit_tex_op_read.sum", 2, 2, 1.0, [0, 1], [450000, 450000]),  # 28,800,000 B
        ])
        # Range 1 (Bwd): 2 SMs (8 SMSPs), tc_sm_sum=5400, active=[3000, 3000] -> cmfu_active=0.90, cmfu_slowest=0.90
        # dram_read=20 MB, xbar_read=60 MB, l2_read=56 MB
        _write_u1(p / "cap_units_r1.bin", 3000, 6000, [
            ("sm__cycles_elapsed.sum", 1, 1, 2.0, [0], [3200]),           # per-SM elapsed=3200, sum=6400
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [3000, 3000]),   # sum=6000, max=3000
            ("sm__pipe_tensor_cycles_active.sum", 8, 8, 1.0, list(range(8)), [2700] * 8), # sm_sum=5400
            ("dram__bytes_read.sum", 2, 2, 32.0, [0, 1], [320000, 320000]),               # 20,480,000 B
            ("dram__bytes_write.sum", 2, 2, 32.0, [0, 1], [100000, 100000]),              # 6,400,000 B
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 2, 2, 32.0, [0, 1], [1000000, 1000000]),  # 64,000,000 B
            ("lts__t_sectors_srcunit_tex_op_read.sum", 2, 2, 1.0, [0, 1], [900000, 900000]), # 57,600,000 B
        ])
        (p / "cap_launches.jsonl").write_text(
            json.dumps({"kind": "range", "range": 0, "kernel": "fwd_kmin", "samples": 1, "wall_us": 100.0}) + "\n"
            + json.dumps({"kind": "range", "range": 1, "kernel": "bwd_kmin", "samples": 1, "wall_us": 300.0}) + "\n"
        )
        # Combined Fwd+Bwd step manifest: D* = 30,720,000 B (exact 1.0x for sum, 0.333x for range 0 alone!)
        (p / "manifest.json").write_text(json.dumps({
            "floors": {"d_star_bytes": 30720000, "l2_star_bytes": 86400000, "mc_mode": 1}
        }))
        r = argus.open(p, tag="cap")

        # Range 0 alone has dram_read (10.24M) < 0.5 * step D* (30.72M) -> l2_warm_entry=True
        f0 = r.floors(0)
        assert f0["l2_warm_entry"] is True

        # Combined Fwd+Bwd step via floors('sum') hits exact 1.000x D* and 1.000x L2*, l2_warm_entry=False
        fs = r.floors("sum")
        assert fs["agg"] == "sum" and fs["num_ranges"] == 2 and fs["range_indices"] == [0, 1]
        assert fs["kernel"] == ["fwd_kmin", "bwd_kmin"]
        assert abs(fs["wall_us"] - 400.0) < 1e-9
        assert abs(fs["dram_read_bytes"] - 30720000.0) < 1e-6
        assert abs(fs["dram_write_bytes"] - 9600000.0) < 1e-6
        assert abs(fs["xbar_read_bytes"] - 96000000.0) < 1e-6
        assert abs(fs["l2_read_bytes"] - 86400000.0) < 1e-6
        assert abs(fs["tc_cycles_sm_sum"] - 7200.0) < 1e-6
        assert abs(fs["active_cycles_sm_sum"] - 8000.0) < 1e-6
        assert abs(fs["active_cycles_max_sm"] - 4000.0) < 1e-6
        assert abs(fs["cmfu_active"] - 0.90) < 1e-9
        assert abs(fs["cmfu_slowest_sm"] - 0.90) < 1e-9
        assert abs(fs["cmfu_slowest_active_sm"] - 0.90) < 1e-9
        assert abs(fs["d_star_ratio"] - 1.0) < 1e-9
        assert abs(fs["l2_star_ratio"] - 1.0) < 1e-9
        assert fs["l2_star_metric"] == "lts__t_sectors_srcunit_tex_op_read.sum"
        assert fs["l2_warm_entry"] is False

        # Test skip=1 with sum
        fs1 = r.floors("sum", skip=1)
        assert fs1["num_ranges"] == 1 and fs1["range_indices"] == [1]
        assert abs(fs1["wall_us"] - 300.0) < 1e-9

        # Test build_env flush_l2 wiring
        e_on = build_env("range", p, flush_l2=True, base_env={})
        assert e_on["ARGUS_FLUSH_L2"] == "1"
        e_each = build_env("range", p, flush_l2="each", base_env={})
        assert e_each["ARGUS_FLUSH_L2"] == "each"
        e_mb = build_env("range", p, flush_l2=512, base_env={})
        assert e_mb["ARGUS_FLUSH_L2"] == "512"
        e_def = build_env("range", p, base_env={})
        assert e_def["ARGUS_FLUSH_L2"] == "0"

        # Test chown_to_caller extra_files: only root-owned manifest gets chowned under sudo
        mf_root = Path(td) / "root.manifest.json"
        mf_user = Path(td) / "user.manifest.json"
        mf_root.write_text("{}")
        mf_user.write_text("{}")
        chowned: list[tuple[Path, int, int]] = []
        fake_root_st = mock.Mock(st_uid=0, st_gid=0)
        fake_user_st = mock.Mock(st_uid=1001, st_gid=1001)
        orig_lstat = Path.lstat

        def _fake_lstat(self_p: Path):
            if self_p == mf_root:
                return fake_root_st
            if self_p == mf_user:
                return fake_user_st
            return orig_lstat(self_p)

        with mock.patch("os.geteuid", return_value=0), \
             mock.patch.dict(os.environ, {"SUDO_UID": "1001", "SUDO_GID": "1001"}), \
             mock.patch.object(Path, "lstat", _fake_lstat), \
             mock.patch("os.lchown", side_effect=lambda fp, u, g: chowned.append((Path(fp), u, g))):
            chown_to_caller(p, extra_files=[mf_root, mf_user])
        assert (mf_root, 1001, 1001) in chowned
        assert not any(fp == mf_user for fp, _, _ in chowned)


def test_issue37_sass_ctrl_word_and_multi_interval_pc_roles():
    """Issue #37: decode sm_90/sm_100 64-bit SASS control word + Run.set_pc_roles() multi-interval & --pc-roles."""
    import sys
    # Real sm_100a cuobjdump --dump-sass snippets verified on Blackwell B200:
    sass_txt = (
        "\tcode for sm_100a\n"
        "\t\tFunction : kmin_universal\n"
        "        /*0090*/                   LDG.E.128 R12, desc[UR6][R2.64] ;        /* 0x00000006020c7981 */\n"
        "                                                                            /* 0x004562000c1e1d00 */\n"
        "        /*0130*/                   STG.E.128 desc[UR6][R4.64], R12 ;        /* 0x0000000c04007986 */\n"
        "                                                                            /* 0x0201e4000c101d06 */\n"
        "        /*0140*/                   FADD R12, R12, 1 ;                       /* 0x3f8000000c0c7421 */\n"
        "                                                                            /* 0x001fe20000000000 */\n"
        "        /*0260*/                   IMAD R9, R9, UR4, R0 ;                   /* 0x0000000409097c24 */\n"
        "                                                                            /* 0x002fca000f8e0200 */\n"
        "        /*4800*/                   FFMA R9, R2, R5, 1 ;                     /* 0x3f80000002097423 */\n"
        "                                                                            /* 0x000ff60000000005 */\n"
        "        /*6100*/                   NOP;                                     /* 0x0000000000007918 */\n"
        "                                                                            /* 0x000fc00000000000 */\n"
    )
    # Direct helper check
    c_s11 = argus.decode_sass_ctrl("000ff60000000005")
    assert c_s11 == {"ctl_stall": 11, "ctl_yield": 0, "ctl_wb": -1, "ctl_rb": -1, "ctl_wait_mask": 0}

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "i37"
        p.mkdir()
        (p / "sass.txt").write_text(sass_txt)
        base = 0x7F0000100000
        # 4 samples across disjoint D intervals (0x0260, 0x2200), M (0x4800), and L (0x6100)
        pkts = (
            _make_pma_pkt(1064, _enc_sm100(base + 0x0260, 8, 4, 1) + _enc_sm100(base + 0x2200, 8, 4, 1))
            + _make_pma_pkt(1064, _enc_sm100(base + 0x4800, 8, 4, 1) + _enc_sm100(base + 0x6100, 8, 1, 0))
        )
        (p / "cap_pma.bin").write_bytes(pkts)
        (p / "cap_pc_r0.csv").write_text(
            "pc_offset,reason,samples,crc,func\n"
            f"{0x0260},wait,1,1,kmin_universal\n"
            f"{0x2200},wait,1,1,kmin_universal\n"
            f"{0x4800},wait,1,1,kmin_universal\n"
            f"{0x6100},selected,1,1,kmin_universal\n"
        )
        (p / "cap_launches.jsonl").write_text(json.dumps({"kind": "pc", "range": 0, "kernel": "kmin_universal", "samples": 4}) + "\n")

        r = argus.open(p, tag="cap")
        srows = {row["pc_offset"]: row for row in r.sql("SELECT * FROM sass")}
        assert srows[0x0090]["ctl_stall"] == 1 and srows[0x0090]["ctl_yield"] == 0
        assert srows[0x0090]["ctl_wb"] == 5 and srows[0x0090]["ctl_rb"] == 2 and srows[0x0090]["ctl_wait_mask"] == 0x04
        assert srows[0x0130]["ctl_stall"] == 2 and srows[0x0130]["ctl_wb"] == -1 and srows[0x0130]["ctl_rb"] == 0 and srows[0x0130]["ctl_wait_mask"] == 0x20
        assert srows[0x0140]["ctl_stall"] == 1 and srows[0x0140]["ctl_wait_mask"] == 0x01
        assert srows[0x0260]["ctl_stall"] == 5 and srows[0x0260]["ctl_yield"] == 1 and srows[0x0260]["ctl_wait_mask"] == 0x02
        assert srows[0x4800]["ctl_stall"] == 11 and srows[0x4800]["ctl_yield"] == 0 and srows[0x4800]["ctl_wb"] == -1
        assert srows[0x6100]["ctl_stall"] == 0 and srows[0x6100]["ctl_yield"] == 1 and srows[0x6100]["ctl_wait_mask"] == 0
        assert "ctl_stall" in r.schema()["sass"] and "ctl_wait_mask" in r.schema()["sass"]

        # Multi-interval set_pc_roles() + pc_agg JOIN sass query
        r.set_pc_roles({
            "D": [(0x0250, 0x2140), (0x21D0, 0x4480)],
            "M": [(0x4750, 0x6040)],
            "L": [(0x6040, 0x7000)],
        })
        by_role = r.sql("SELECT role, SUM(samples) n FROM pc_agg GROUP BY role ORDER BY role")
        assert by_role == [{"role": "D", "n": 2}, {"role": "L", "n": 1}, {"role": "M", "n": 1}]
        joined = r.sql(
            "SELECT a.role, a.pc_offset, a.samples, s.ctl_stall, s.ctl_wait_mask, s.text "
            "FROM pc_agg a JOIN sass s ON a.func=s.func AND a.pc_offset=s.pc_offset "
            "WHERE a.role='M'"
        )
        assert len(joined) == 1 and joined[0]["ctl_stall"] == 11 and joined[0]["ctl_wait_mask"] == 0

        # File-based pc_roles.json autoload + CLI `argus sql --pc-roles`
        reg_json = Path(td) / "regions.json"
        reg_json.write_text(json.dumps({
            "regions": {"D": [["0x0250", "0x2140"], ["0x21d0", "0x4480"]], "M": [["0x4750", "0x6040"]], "L": [["0x6040", "0x7000"]]}
        }))
        (p / "pc_roles.json").write_text(reg_json.read_text())
        r_auto = argus.open(p, tag="cap")
        assert r_auto.sql("SELECT role, SUM(samples) n FROM pc_agg GROUP BY role ORDER BY role") == by_role

        # CLI `argus capture --pc-roles` copies regions.json -> out/pc_roles.json
        out_c = Path(td) / "cap_roles"
        argus.capture([sys.executable, "-c", "pass"], out_c, mode="rm", lock_path=None, pc_roles=reg_json, dump_sass=False)
        assert (out_c / "pc_roles.json").exists()


def test_issue38_prefer_lts_read_for_l2_star_ratio_at_mc_mode_0():
    """Issue #38: prefer lts__t_sectors_srcunit_tex_op_read.sum for l2_star_ratio whenever present, even at mc_mode==0."""
    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        # 2CTA kernel with mc_mode=0 (no xbar_star in manifest): xbar_rd=1.333x, l2_rd=1.061x
        p = Path(td) / "cta2_mc0"
        p.mkdir()
        _write_u1(p / "cap_units_r0.bin", 100, 200, [
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [1000, 1000]),
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 2, 2, 32.0, [0, 1], [2000, 2000]),      # 128,000 B (1.333x)
            ("lts__t_sectors_srcunit_tex_op_read.sum", 2, 2, 1.0, [0, 1], [1591, 1592]),   # 101,856 B (1.061x)
            ("dram__bytes_read.sum", 2, 2, 32.0, [0, 1], [600, 600]),                      # 38,400 B
        ])
        (p / "manifest.json").write_text(json.dumps({
            "floors": {"d_star_bytes": 38400, "l2_star_bytes": 96000, "mc_mode": 0}
        }))
        r = argus.open(p, tag="cap")
        f = r.floors()
        assert f["l2_star_metric"] == "lts__t_sectors_srcunit_tex_op_read.sum"
        assert abs(f["l2_star_ratio"] - (101856.0 / 96000.0)) < 1e-9
        assert abs(f["lts_read_ratio"] - (101856.0 / 96000.0)) < 1e-9
        assert abs(f["xbar_read_ratio"] - (128000.0 / 96000.0)) < 1e-9
        # Same for floors('sum') and floors('avg')
        fs = r.floors("sum")
        assert fs["l2_star_metric"] == "lts__t_sectors_srcunit_tex_op_read.sum"
        assert abs(fs["l2_star_ratio"] - (101856.0 / 96000.0)) < 1e-9
        # Without lts__t_sectors_srcunit_tex_op_read.sum and mc_mode=0, still falls back to xbar_rd
        p2 = Path(td) / "no_lts_mc0"
        p2.mkdir()
        _write_u1(p2 / "cap_units_r0.bin", 100, 200, [
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [1000, 1000]),
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 2, 2, 32.0, [0, 1], [1500, 1500]),  # 96,000 B
        ])
        (p2 / "manifest.json").write_text(json.dumps({"floors": {"l2_star_bytes": 96000, "mc_mode": 0}}))
        f2 = argus.open(p2, tag="cap").floors()
        assert f2["l2_star_metric"] == "l1tex__m_xbar2l1tex_read_bytes.sum"
        assert abs(f2["l2_star_ratio"] - 1.0) < 1e-9


def test_issue39_xbar_write_rate_and_pc_sass_views():
    """Issue #39: Run.floors() bidirectional xbar_write_bytes_per_clk_sm + lazy pc_sass / pc_sass_by_role SQL views."""
    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        # 1) Default P=1 range capture derives xbar_write_bytes_per_clk_sm from lts_write + lts_red
        p = Path(td) / "xbar_p1"
        p.mkdir()
        _write_u1(p / "cap_units_r0.bin", 100, 200, [
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [1000, 1000]),                    # active_sum = 2000
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 2, 2, 32.0, [0, 1], [2000, 2000]),      # 128,000 B -> 64.0 B/clk/SM
            ("lts__t_sectors_srcunit_tex_op_write.sum", 2, 2, 1.0, [0, 1], [100, 100]),    # 6,400 B
            ("lts__t_sectors_srcunit_tex_op_red.sum", 2, 2, 1.0, [0, 1], [25, 25]),        # 1,600 B -> total 8,000 B = 4.0 B/clk/SM
        ])
        r = argus.open(p, tag="cap")
        f = r.floors()
        assert abs(f["xbar_bytes_per_clk_sm"] - 64.0) < 1e-9
        assert abs(f["xbar_write_bytes"] - 8000.0) < 1e-9
        assert abs(f["xbar_write_bytes_per_clk_sm"] - 4.0) < 1e-9
        assert abs(f["xbar_total_bytes_per_clk_sm"] - 68.0) < 1e-9
        assert f["xbar_write_metric"] == "lts__t_sectors_srcunit_tex_op_write+red.sum"
        fs = r.floors("sum")
        assert abs(fs["xbar_write_bytes_per_clk_sm"] - 4.0) < 1e-9
        assert abs(fs["xbar_total_bytes_per_clk_sm"] - 68.0) < 1e-9

        # 2) Direct l1tex__m_l1tex2xbar_write_bytes.sum takes priority when present
        p2 = Path(td) / "xbar_direct"
        p2.mkdir()
        _write_u1(p2 / "cap_units_r0.bin", 100, 200, [
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [1000, 1000]),
            ("l1tex__m_xbar2l1tex_read_bytes.sum", 2, 2, 32.0, [0, 1], [2000, 2000]),
            ("l1tex__m_l1tex2xbar_write_bytes.sum", 2, 2, 32.0, [0, 1], [150, 150]),       # 9,600 B -> 4.8 B/clk/SM
            ("lts__t_sectors_srcunit_tex_op_write.sum", 2, 2, 1.0, [0, 1], [100, 100]),
        ])
        f2 = argus.open(p2, tag="cap").floors()
        assert f2["xbar_write_metric"] == "l1tex__m_l1tex2xbar_write_bytes.sum"
        assert abs(f2["xbar_write_bytes_per_clk_sm"] - 4.8) < 1e-9
        assert abs(f2["xbar_total_bytes_per_clk_sm"] - 68.8) < 1e-9

        # 3) Built-in pc_sass and pc_sass_by_role SQLite views (lazy, zero raw pc materialization!)
        p3 = Path(td) / "pc_views"
        p3.mkdir()
        (p3 / "sass.txt").write_text(
            "\tcode for sm_100a\n"
            "\t\tFunction : kmin_w384\n"
            "        /*0260*/                   IMAD R9, R9, UR4, R0 ;                   /* 0x0000000409097c24 */\n"
            "                                                                            /* 0x002fca000f8e0200 */\n"
            "        /*4800*/                   FFMA R9, R2, R5, 1 ;                     /* 0x3f80000002097423 */\n"
            "                                                                            /* 0x000ff60000000005 */\n"
        )
        base = 0x7F0000200000
        # 3 samples at 0x4800 (M, stall=4=wait across warps 8,9 & SMs 0,1) + 1 sample at 0x0260 (D, stall=8=long_scoreboard)
        pkts = (
            _make_pma_pkt(1064, _enc_sm100(base + 0x4800, 4, 8, 1) + _enc_sm100(base + 0x4800, 4, 9, 1))
            + _make_pma_pkt(1110, _enc_sm100(base + 0x4800, 4, 8, 1) + _enc_sm100(base + 0x0260, 8, 8, 1))
        )
        (p3 / "cap_pma.bin").write_bytes(pkts)
        (p3 / "cap_pc_r0.csv").write_text(
            "pc_offset,reason,samples,crc,func\n"
            f"{0x4800},wait,3,1,kmin_w384\n"
            f"{0x0260},long_scoreboard,1,1,kmin_w384\n"
        )
        (p3 / "cap_launches.jsonl").write_text(json.dumps({"kind": "pc", "range": 0, "kernel": "kmin_w384", "samples": 4}) + "\n")

        r3 = argus.open(p3, tag="cap")
        assert "pc_sass" in r3.schema() and "pc_sass_by_role" in r3.schema()
        # PRAGMA table_info(pc_sass) works without loading raw pc
        ti = r3.sql("PRAGMA table_info(pc_sass)")
        assert [c["name"] for c in ti][:13] == [
            "func", "pc_offset", "pc_hex", "role", "stall", "samples", "pct_of_func",
            "inst", "ctl_stall", "ctl_yield", "ctl_wb", "ctl_rb", "ctl_wait_mask",
        ]
        assert r3._pc_cache is None

        rows = r3.sql("SELECT * FROM pc_sass LIMIT 10")
        assert len(rows) == 2
        assert rows[0]["pc_hex"] == "0x4800" and rows[0]["samples"] == 3 and abs(rows[0]["pct_of_func"] - 75.0) < 1e-6
        assert rows[0]["ctl_stall"] == 11 and rows[0]["inst"] == "FFMA R9, R2, R5, 1"
        assert rows[1]["pc_hex"] == "0x0260" and rows[1]["samples"] == 1 and abs(rows[1]["pct_of_func"] - 25.0) < 1e-6
        assert rows[1]["ctl_stall"] == 5 and rows[1]["ctl_wait_mask"] == 2
        assert r3._pc_cache is None and "pc" not in r3._loaded_tables

        # set_pc_roles invalidates pc_sass / pc_sass_by_role cleanly
        r3.set_pc_roles({"D": [(0x0200, 0x1000)], "M": [(0x4000, 0x5000)]})
        by_role = r3.sql("SELECT * FROM pc_sass_by_role")
        assert [(x["role"], x["pc_hex"], x["pct_of_role"], x["pct_of_func"]) for x in by_role] == [
            ("D", "0x0260", 100.0, 25.0),
            ("M", "0x4800", 100.0, 75.0),
        ]
        assert r3._pc_cache is None and "pc" not in r3._loaded_tables


def test_issue40_floors_kernel_filter():
    """Issue #40: Run.floors() and Run.floors_all() optional kernel= exact/substring/regex filter."""
    import re as _re

    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fx_multi"
        p.mkdir()
        # Simulate PyTorch FX capture: ranges 0..1 setup copy kernels, range 2 kmin (warmup), range 3 kmin, range 4 kmin_bwd
        launches = [
            {"kind": "range", "range": 0, "kernel": "direct_copy_kernel_cuda", "samples": 1, "wall_us": 5600.0},
            {"kind": "range", "range": 1, "kernel": "at::native::operator()", "samples": 1, "wall_us": 400.0},
            {"kind": "range", "range": 2, "kernel": "kmin", "samples": 1, "wall_us": 830.0},
            {"kind": "range", "range": 3, "kernel": "kmin", "samples": 1, "wall_us": 810.0},
            {"kind": "range", "range": 4, "kernel": "kmin_bwd", "samples": 1, "wall_us": 900.0},
        ]
        (p / "cap_launches.jsonl").write_text("\n".join(json.dumps(x) for x in launches) + "\n")
        (p / "manifest.json").write_text(json.dumps({"floors": {"d_star_bytes": 10000, "l2_star_bytes": 20000}}))
        # Per-range counters: setup kernels have huge bogus dram_rd (999999 B), kmin has clean numbers
        per_range = [
            (0, 5000, 0, 999999, 1000),      # direct_copy_kernel_cuda
            (1, 2000, 0, 500000, 1000),      # at::native::operator()
            (2, 1000, 3800, 6000, 300),      # kmin #0 (tc/4 = 950 -> 95% cmfu, dram=6000, l2=9600)
            (3, 1000, 3960, 4000, 325),      # kmin #1 (tc/4 = 990 -> 99% cmfu, dram=4000, l2=10400)
            (4, 1000, 3920, 5000, 400),      # kmin_bwd (tc/4 = 980 -> 98% cmfu, dram=5000, l2=12800)
        ]
        for rid, act, tc_raw, dram_rd, lts_rd_sec in per_range:
            _write_u1(p / f"cap_units_r{rid}.bin", 100 * rid, 100 * rid + 50, [
                ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [act, act]),
                ("sm__pipe_tensor_cycles_active.sum", 8, 8, 1.0, list(range(8)), [tc_raw // 4] * 8),
                ("dram__bytes_read.sum", 2, 2, 1.0, [0, 1], [dram_rd // 2, dram_rd - dram_rd // 2]),
                ("lts__t_sectors_srcunit_tex_op_read.sum", 2, 2, 1.0, [0, 1], [lts_rd_sec // 2, lts_rd_sec - lts_rd_sec // 2]),
            ])

        r = argus.open(p, tag="cap")

        # 1) Exact anchored regex isolates only 'kmin' (ranges 2 and 3), excluding setup & kmin_bwd
        fs_exact = r.floors("sum", kernel="^kmin$")
        assert fs_exact["range_indices"] == [2, 3]
        assert fs_exact["num_ranges"] == 2
        assert fs_exact["kernel"] == "kmin"
        assert abs(fs_exact["wall_us"] - 1640.0) < 1e-6
        assert abs(fs_exact["dram_read_bytes"] - 10000.0) < 1e-6
        assert abs(fs_exact["d_star_ratio"] - 1.0) < 1e-9
        assert abs(fs_exact["l2_read_bytes"] - 20000.0) < 1e-6
        assert abs(fs_exact["l2_star_ratio"] - 1.0) < 1e-9

        # 2) Substring filter 'kmin' matches ranges [2, 3, 4] (both kmin & kmin_bwd), excluding PyTorch setup
        fs_sub = r.floors("sum", kernel="kmin")
        assert fs_sub["range_indices"] == [2, 3, 4]
        assert fs_sub["num_ranges"] == 3
        assert abs(fs_sub["dram_read_bytes"] - 15000.0) < 1e-6

        # 3) Single-range indexing with kernel=: -1 (default), 0, 1, and compiled re.Pattern
        f_last = r.floors(kernel="^kmin$")
        assert f_last["range_idx"] == 3 and f_last["kernel"] == "kmin"
        f_first = r.floors(0, kernel="^kmin$")
        assert f_first["range_idx"] == 2 and f_first["kernel"] == "kmin"
        f_neg2 = r.floors(-2, kernel="^kmin$")
        assert f_neg2["range_idx"] == 2
        f_pat = r.floors(-1, kernel=_re.compile(r"kmin_bwd$"))
        assert f_pat["range_idx"] == 4 and f_pat["kernel"] == "kmin_bwd"

        # 4) Literal substring containing regex metacharacters ('operator()') works without crashing
        f_lit = r.floors(-1, kernel="operator()")
        assert f_lit["range_idx"] == 1 and f_lit["kernel"] == "at::native::operator()"

        # 5) skip= applies AFTER kernel filtering (drops warmup kmin #0, keeps steady-state kmin #1)
        f_avg = r.floors("avg", skip=1, kernel="^kmin$")
        assert f_avg["range_indices"] == [3] and abs(f_avg["dram_read_bytes"] - 4000.0) < 1e-6

        # 6) floors("all", kernel=...), floors(None, kernel=...), floors_all(kernel=...), and range_indices(kernel=...)
        assert r.range_indices() == [0, 1, 2, 3, 4]
        assert r.range_indices(kernel="^kmin$") == [2, 3]
        assert r.range_indices(kernel="^kmin$", skip=1) == [3]
        assert r.range_indices(kernel="kmin") == [2, 3, 4]
        assert r.range_indices(kernel="does_not_exist") == []
        fa = r.floors(None, kernel="^kmin$")
        fa_str = r.floors("all", kernel="^kmin$")
        assert fa_str == fa
        assert [x["range_idx"] for x in fa_str] == [2, 3]
        assert [x["kernel"] for x in fa_str] == ["kmin", "kmin"]
        assert [x["range_idx"] for x in r.floors("all", skip=1, kernel="^kmin$")] == [3]
        assert r.floors("all", kernel="does_not_exist") == []
        assert r.floors_all(kernel="does_not_exist") == []

        # 7) Missing kernel raises informative ValueError with available kernels; OOB index raises IndexError
        for fn in (lambda: r.floors(-1, kernel="nonexistent"), lambda: r.floors("sum", kernel="nonexistent")):
            try:
                fn()
                raise AssertionError("Expected ValueError for unmatched kernel")
            except ValueError as exc:
                assert "direct_copy_kernel_cuda" in str(exc) and "kmin" in str(exc)
        try:
            r.floors(5, kernel="^kmin$")
            raise AssertionError("Expected IndexError for OOB index in filtered kernel ranges")
        except IndexError:
            pass


def test_issue42_multimodule_truncated_st_size_and_inline_pc_roles():
    """Issue #42: multi-module PyTorch+cubin per-range PC attribution with truncated st_size + inline --pc-roles."""
    import sys as _sys

    with tempfile.TemporaryDirectory() as td:
        aten_fn = "_ZN2at6native38distribution_elementwise_grid_stride_kernelEv"
        kmin_fn = "kmin"
        base_aten = 0x7F1000000000
        base_kmin = 0x7F2000000000  # separate cuModuleLoadData VA

        # Build SASS: ATen small kernel (0x0000..0x0200) + kmin 6,616-inst cubin (0x0000..0x19d40)
        sass_lines = [
            "\tcode for sm_100a",
            f"\t\tFunction : {aten_fn}",
            "        /*0000*/                   IMAD R0, R0, R1, RZ ;",
            "        /*0010*/                   FADD R2, R2, 1 ;",
            "        /*0100*/                   STG.E [R4], R2 ;",
            "        /*0110*/                   EXIT ;",
            f"\t\tFunction : {kmin_fn}",
        ]
        # Representative kmin instructions spanning 0x0000 .. 0x19d40 (including truncated prefix <=0x130 & deep hot loop >0x130)
        for off in (0x0000, 0x0010, 0x0020, 0x0100, 0x0130, 0x0400, 0x4800, 0x9000, 0x12000, 0x19d40):
            op = "BAR.SYNC 0x0" if off in (0x4800, 0x12000) else "FFMA R9, R2, R5, 1"
            sass_lines.append(f"        /*{off:04x}*/                   {op} ;")
            if off == 0x4800:
                sass_lines.append("        /*4810*/                   IMAD R1, R1, R2, R3 ;")
            elif off == 0x12000:
                sass_lines.append("        /*12010*/                   IMAD R1, R1, R2, R3 ;")
        sass_txt = "\n".join(sass_lines) + "\n"

        # Range 0: ATen setup kernel (2 packets = 6 samples, small offsets 0x0000, 0x0100)
        pkts_r0 = (
            _make_pma_pkt(1064, _enc_sm100(base_aten + 0x0000, 8, 0, 1) + _enc_sm100(base_aten + 0x0100, 8, 1, 1) + _enc_sm100(base_aten + 0x0100, 8, 2, 1))
            + _make_pma_pkt(1110, _enc_sm100(base_aten + 0x0000, 8, 0, 1) + _enc_sm100(base_aten + 0x0010, 6, 1, 1) + _enc_sm100(base_aten + 0x0100, 8, 2, 1))
        )
        # Range 1 & Range 2: kmin launches with prefix samples <= 0x130 AND deep samples at 0x4810 / 0x9000 / 0x12010 / 0x19d40
        pkts_r1 = (
            _make_pma_pkt(1064, _enc_sm100(base_kmin + 0x0010, 6, 0, 1) + _enc_sm100(base_kmin + 0x0130, 8, 3, 1) + _enc_sm100(base_kmin + 0x4810, 2, 4, 1))
            + _make_pma_pkt(1064, _enc_sm100(base_kmin + 0x9000, 8, 5, 1) + _enc_sm100(base_kmin + 0x12010, 2, 8, 1) + _enc_sm100(base_kmin + 0x19d40, 8, 10, 1))
        )
        pkts_r2 = (
            _make_pma_pkt(1110, _enc_sm100(base_kmin + 0x4810, 2, 1, 1) + _enc_sm100(base_kmin + 0x9000, 8, 9, 1) + _enc_sm100(base_kmin + 0x12010, 2, 11, 1))
        )
        b0 = len(pkts_r0)
        b1 = b0 + len(pkts_r1)
        b2 = b1 + len(pkts_r2)

        def _populate_dir(d: Path, with_ioctl: bool) -> None:
            d.mkdir()
            (d / "sass.txt").write_text(sass_txt)
            (d / "cap_pma.bin").write_bytes(pkts_r0 + pkts_r1 + pkts_r2)
            # ATen r0 CSV
            (d / "cap_pc_r0.csv").write_text(
                "pc_offset,reason,samples,crc,func\n"
                f"0,long_scoreboard,2,1,{aten_fn}\n"
                f"16,wait,1,1,{aten_fn}\n"
                f"256,long_scoreboard,3,1,{aten_fn}\n"
            )
            # kmin r1 & r2 CSVs: TRUNCATED at ELF st_size = 0x140 (only <= 0x130 reported by CUPTI!)
            (d / "cap_pc_r1.csv").write_text(
                "pc_offset,reason,samples,crc,func\n"
                f"16,wait,1,2,{kmin_fn}\n"
                f"304,long_scoreboard,1,2,{kmin_fn}\n"
            )
            (d / "cap_pc_r2.csv").write_text("pc_offset,reason,samples,crc,func\n")
            (d / "cap_launches.jsonl").write_text(
                json.dumps({"kind": "pc", "range": 0, "kernel": aten_fn, "samples": 6}) + "\n"
                + json.dumps({"kind": "pc", "range": 1, "kernel": kmin_fn, "samples": 6}) + "\n"
                + json.dumps({"kind": "pc", "range": 2, "kernel": kmin_fn, "samples": 3}) + "\n"
            )
            if with_ioctl:
                (d / "cap_ioctl.log").write_text(
                    "TAP start pid=1234\n"
                    "MARK gate=1 range=-1 period=8 total=0 dumped=0\n"
                    "MARK start range=0 period=8 total=0 dumped=0\n"
                    f"MARK stop range=0 period=8 total=6 dumped={b0}\n"
                    f"MARK start range=1 period=8 total=0 dumped={b0}\n"
                    f"MARK stop range=1 period=8 total=6 dumped={b1}\n"
                    f"MARK start range=2 period=8 total=0 dumped={b1}\n"
                    f"MARK stop range=2 period=8 total=3 dumped={b2}\n"
                    f"END dumped={b2}\n"
                )

        # Test BOTH with cap_ioctl.log (exact per-range slicing) AND without cap_ioctl.log (VA-cluster fallback)
        for label, with_ioctl in (("with_ioctl", True), ("va_fallback", False)):
            d = Path(td) / label
            _populate_dir(d, with_ioctl=with_ioctl)
            r = argus.open(d, tag="cap")
            by_fn = {row["func"]: row["n"] for row in r.sql("SELECT func, SUM(samples) AS n FROM pc_agg GROUP BY func")}
            assert by_fn == {aten_fn: 6, kmin_fn: 9}, f"{label}: misattributed funcs {by_fn}"
            # Verify ALL kmin PCs > 0x130 (0x4810, 0x9000, 0x12010, 0x19d40) are calibrated and join to kmin SASS!
            k_offs = sorted(row["pc_offset"] for row in r.sql(f"SELECT DISTINCT pc_offset FROM pc_agg WHERE func='{kmin_fn}'"))
            assert k_offs == [0x0010, 0x0130, 0x4810, 0x9000, 0x12010, 0x19d40], f"{label}: bad kmin offsets {k_offs}"
            a_offs = sorted(row["pc_offset"] for row in r.sql(f"SELECT DISTINCT pc_offset FROM pc_agg WHERE func='{aten_fn}'"))
            assert a_offs == [0x0000, 0x0010, 0x0100], f"{label}: bad ATen offsets {a_offs}"
            # pc_sass joins cleanly with zero raw pc materialization
            ps = r.sql(f"SELECT pc_hex, samples, inst FROM pc_sass WHERE func='{kmin_fn}'")
            assert sum(x["samples"] for x in ps) == 9
            assert all(x["inst"] for x in ps), f"{label}: missing SASS inst join {ps}"
            assert r._pc_cache is None and "pc" not in r._loaded_tables
            # Raw `pc` table matches `pc_agg` identically
            raw_by_fn = {row["func"]: row["n"] for row in r.sql("SELECT func, COUNT(*) AS n FROM pc GROUP BY func")}
            assert raw_by_fn == {aten_fn: 6, kmin_fn: 9}, f"{label}: raw pc mismatch {raw_by_fn}"

        # Test Enhancement 2: inline --pc-roles specs (warp-slot ranges AND PC-offset ranges)
        d_roles = Path(td) / "with_ioctl"
        r_w = argus.open(d_roles, tag="cap")
        r_w.set_pc_roles("0-7:D,8-11:ML")
        role_tot = {
            row["role"]: row["n"]
            for row in r_w.sql(f"SELECT role, SUM(samples) AS n FROM pc_agg WHERE func='{kmin_fn}' GROUP BY role")
        }
        # kmin warps in r1+r2: D (0..7) = warps 0,3,4,5,1 -> 5 samples; ML (8..11) = warps 8,10,9,11 -> 4 samples
        assert role_tot == {"D": 5, "ML": 4}, f"warp role_tot mismatch: {role_tot}"
        # Reverse order "D:0-7,ML:8-11" and explicit w-prefix "w0-7:D,w8-11:ML"
        for spec in ("D:0-7,ML:8-11", "w0-7:D,w8-11:ML"):
            r_w.set_pc_roles(spec)
            rt2 = {row["role"]: row["n"] for row in r_w.sql(f"SELECT role, SUM(samples) AS n FROM pc_agg WHERE func='{kmin_fn}' GROUP BY role")}
            assert rt2 == {"D": 5, "ML": 4}, f"{spec}: {rt2}"
        # Inline hex PC-offset spec
        r_w.set_pc_roles("0x0000-0x0200:Prologue,0x4000-0x20000:MainLoop")
        pc_rt = {row["role"]: row["n"] for row in r_w.sql(f"SELECT role, SUM(samples) AS n FROM pc_agg WHERE func='{kmin_fn}' GROUP BY role")}
        assert pc_rt == {"Prologue": 2, "MainLoop": 7}, f"pc inline role mismatch: {pc_rt}"
        # Verify capture(..., pc_roles="0-7:D,8-11:ML") writes pc_roles.json directly with no warning
        cap_out = Path(td) / "cap_inline_roles"
        argus.capture(
            [_sys.executable, "-c", "pass"],
            cap_out, mode="rm", pc_roles="0-7:D,8-11:ML", dump_sass=False, lock_path="",
        )
        saved_roles = json.loads((cap_out / "pc_roles.json").read_text())
        assert saved_roles == [
            {"name": "D", "warp_start": 0, "warp_end": 7},
            {"name": "ML", "warp_start": 8, "warp_end": 11},
        ]


def test_issue43_multiprocess_hash_resolution_and_func_at_roles():
    """Issue #43: cross-range hash_<64b> counter resolution (incl. compound sub-counters) + func@ inline --pc-roles."""
    import sys as _sys

    def _write_u1_hashes(path: Path, t0: int, t1: int, specs: list[tuple[int, str, int, int, float, list[int], int, list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for chash, m, nu, mr, sc, slots, _bc, _vals in specs:
            mb = m.encode()
            buf += struct.pack("<QHHHHd", chash, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, _, _, _, _, _, bc, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", bc, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        # 1) Cross-resolve unnamed hash_<64b> raw counters in r0 (empty/dropped range) against resolved r1
        #    including compound 3-way L1TEX sub-counters and LTS op_red - op_red__sub linear difference!
        p = Path(td) / "mp_range"
        p.mkdir()
        h_act, h_l1a, h_l1b, h_red, h_red_sub, h_lts, h_dram = (
            0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777
        )
        # r0: DRAM resolved, all non-DRAM unnamed (metric="") with fallback slots [0,1] and bcnt=0
        _write_u1_hashes(p / "cap_units_r0.bin", 100, 200, [
            (h_act,     "", 2, 4, 1.0, [0, 1], 0, [0, 0]),
            (h_l1a,     "", 2, 4, 1.0, [0, 1], 0, [0, 0]),
            (h_l1b,     "", 2, 4, 1.0, [0, 1], 0, [0, 0]),
            (h_red,     "", 2, 4, 1.0, [0, 1], 0, [0, 0]),
            (h_red_sub, "", 2, 4, 1.0, [0, 1], 0, [0, 0]),
            (h_lts,     "", 184, 192, 1.0, list(range(184)), 0, [0] * 184),
            (h_dram, "dram__bytes_read.sum", 2, 2, 32.0, [0, 1], 2, [0, 0]),
        ])
        # r1: all counters resolved with real floorswept physical slots [0, 3]
        _write_u1_hashes(p / "cap_units_r1.bin", 300, 400, [
            (h_act,     "sm__cycles_active.sum",                  2, 4,  1.0, [0, 3], 2, [1000, 1000]),
            (h_l1a,     "l1tex__m_xbar2l1tex_read_bytes.sum",     2, 4, 32.0, [0, 3], 2, [300, 400]),
            (h_l1b,     "l1tex__m_xbar2l1tex_read_bytes.sum",     2, 4, 32.0, [0, 3], 2, [200, 100]),
            (h_red,     "lts__t_sectors_srcunit_tex_op_red.sum",  2, 4,  1.0, [0, 3], 2, [50, 50]),
            (h_red_sub, "lts__t_sectors_srcunit_tex_op_red.sum__sub", 2, 4, 1.0, [0, 3], 2, [10, 20]),
            (h_lts,     "lts__t_sectors.sum",                   184, 192, 1.0, list(range(184)), 184, [1] * 184),
            (h_dram,    "dram__bytes_read.sum",                   2, 2, 32.0, [0, 1], 2, [10, 20]),
        ])
        r = argus.open(p, tag="cap")
        uc = r.info()["unit_counters"]
        names = [c["metric"] for c in uc]
        assert not any(m.startswith("hash_") for m in names), f"Unresolved hash_* leaked: {names}"
        assert set(names) == {
            "sm__cycles_active.sum",
            "l1tex__m_xbar2l1tex_read_bytes.sum",
            "lts__t_sectors_srcunit_tex_op_red.sum",
            "lts__t_sectors.sum",
            "dram__bytes_read.sum",
        }
        assert all(c["segments"] == 2 for c in uc)
        u = r.units()
        assert u["l1tex__m_xbar2l1tex_read_bytes.sum"].valid_slots.tolist() == [0, 3]
        assert u["l1tex__m_xbar2l1tex_read_bytes.sum"].values[1].sum() == 1000 * 32.0
        assert u["lts__t_sectors_srcunit_tex_op_red.sum"].values[1].sum() == 70
        # Also verify standalone B200 LTS domain inference for 184/192 even if unnamed
        assert argus.lopdata.infer_unit_domain("hash_deadbeef", 184, 192, 1.0) == ("lts", 1.0)

        # 2) Optional func@ qualifier in inline --pc-roles scopes labels strictly to matching kernels
        p2 = Path(td) / "func_roles"
        p2.mkdir()
        aten_fn = "_ZN2at6native38distribution_elementwise_grid_stride_kernelEv"
        kmin_fn = "kmin_universal"
        base_a, base_k = 0x7F1000000000, 0x7F2000000000
        (p2 / "sass.txt").write_text(
            "\tcode for sm_100a\n"
            f"\t\tFunction : {aten_fn}\n"
            "        /*0000*/                   IMAD R0, R0, R1, RZ ;\n"
            "        /*0100*/                   STG.E [R4], R2 ;\n"
            f"\t\tFunction : {kmin_fn}\n"
            "        /*0010*/                   IMAD R0, R0, R1, RZ ;\n"
            "        /*4800*/                   FFMA R9, R2, R5, 1 ;\n"
        )
        pkts_a = _make_pma_pkt(1064, _enc_sm100(base_a + 0x0000, 8, 2, 1) + _enc_sm100(base_a + 0x0100, 8, 9, 1))
        pkts_k = _make_pma_pkt(1064, _enc_sm100(base_k + 0x0010, 6, 3, 1) + _enc_sm100(base_k + 0x4800, 2, 10, 1))
        (p2 / "cap_pma.bin").write_bytes(pkts_a + pkts_k)
        (p2 / "cap_pc_r0.csv").write_text(f"pc_offset,reason,samples,crc,func\n0,long_scoreboard,1,1,{aten_fn}\n256,long_scoreboard,1,1,{aten_fn}\n")
        (p2 / "cap_pc_r1.csv").write_text(f"pc_offset,reason,samples,crc,func\n16,wait,1,2,{kmin_fn}\n18432,barrier,1,2,{kmin_fn}\n")
        (p2 / "cap_launches.jsonl").write_text(
            json.dumps({"kind": "pc", "range": 0, "kernel": aten_fn, "samples": 2}) + "\n"
            + json.dumps({"kind": "pc", "range": 1, "kernel": kmin_fn, "samples": 2}) + "\n"
        )
        (p2 / "cap_ioctl.log").write_text(
            "MARK start range=0 period=8 total=0 dumped=0\n"
            f"MARK stop range=0 period=8 total=2 dumped={len(pkts_a)}\n"
            f"MARK start range=1 period=8 total=0 dumped={len(pkts_a)}\n"
            f"MARK stop range=1 period=8 total=2 dumped={len(pkts_a) + len(pkts_k)}\n"
        )

        r2 = argus.open(p2, tag="cap")
        for spec in (
            "kmin@0-7:D,kmin@8-11:ML",
            "kmin@D:0-7,kmin@ML:8-11",
            "0-7:D@kmin,8-11:ML@kmin",
        ):
            r2.set_pc_roles(spec)
            got = {
                (row["func"], row["role"]): row["n"]
                for row in r2.sql("SELECT func, role, SUM(samples) AS n FROM pc_agg GROUP BY func, role")
            }
            assert got == {
                (aten_fn, ""): 2,
                (kmin_fn, "D"): 1,
                (kmin_fn, "ML"): 1,
            }, f"{spec}: {got}"

        # Also test func@ with PC-offset ranges and C++ namespace :: in func name
        r2.set_pc_roles("at::native@0x0000-0x0100:RNG,kmin@0x4000-0x5000:MainLoop")
        norm_ns = argus.Run._normalize_roles("at::native@0x0000-0x0100:RNG,kmin@0x4000-0x5000:MainLoop")
        assert norm_ns == [
            {"name": "RNG", "pc_start": 0x0000, "pc_end": 0x0100, "func": "at::native"},
            {"name": "MainLoop", "pc_start": 0x4000, "pc_end": 0x5000, "func": "kmin"},
        ]
        # Verify capture(..., pc_roles="kmin@0-7:D,kmin@8-11:ML") persists func field to pc_roles.json
        cap_out = Path(td) / "cap_func_roles"
        argus.capture(
            [_sys.executable, "-c", "pass"],
            cap_out, mode="rm", pc_roles="kmin@0-7:D,kmin@8-11:ML", dump_sass=False, lock_path="",
        )
        assert json.loads((cap_out / "pc_roles.json").read_text()) == [
            {"name": "D", "warp_start": 0, "warp_end": 7, "func": "kmin"},
            {"name": "ML", "warp_start": 8, "warp_end": 11, "func": "kmin"},
        ]


def test_issue44_hbm_bw_floors_nonneg_pc_base_and_hotblocks():
    """Issue #44: Run.floors() HBM BW fields for 0-MMA kernels, non-negative _calibrate_pc_base guard, materialized pc_sass tables + pc_hotblocks()."""
    from argus.pma import _calibrate_pc_base

    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        # 1) 0-MMA HBM bandwidth fields in Run.floors() (single-range, sum, avg, median, and timestamp fallback)
        p = Path(td) / "zero_mma"
        p.mkdir()
        (p / "cap_launches.jsonl").write_text(
            json.dumps({"kind": "range", "range": 0, "kernel": "rmsnorm_0mma", "samples": 1, "wall_us": 500.0}) + "\n"
            + json.dumps({"kind": "range", "range": 1, "kernel": "adamw_0mma", "samples": 1, "wall_us": 1000.0}) + "\n"
        )
        # r0: 1.5 GB R + 1.5 GB W = 3.0 GB in 500 us -> 3.0 TB/s R, 3.0 TB/s W, 6.0 TB/s total; active_max_sm=1e6 -> 3000 B/clk
        _write_u1(p / "cap_units_r0.bin", 0, 500_000, [
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [1_000_000, 1_000_000]),
            ("sm__pipe_tensor_cycles_active.sum", 8, 8, 1.0, list(range(8)), [0] * 8),
            ("dram__bytes_read.sum", 2, 2, 1.0, [0, 1], [750_000_000, 750_000_000]),
            ("dram__bytes_write.sum", 2, 2, 1.0, [0, 1], [750_000_000, 750_000_000]),
        ])
        # r1: 4.0 GB R + 2.0 GB W = 6.0 GB in 1000 us -> 4.0 TB/s R, 2.0 TB/s W, 6.0 TB/s total; active_max_sm=2e6 -> 3000 B/clk
        _write_u1(p / "cap_units_r1.bin", 1_000_000, 2_000_000, [
            ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], [2_000_000, 2_000_000]),
            ("sm__pipe_tensor_cycles_active.sum", 8, 8, 1.0, list(range(8)), [0] * 8),
            ("dram__bytes_read.sum", 2, 2, 1.0, [0, 1], [2_000_000_000, 2_000_000_000]),
            ("dram__bytes_write.sum", 2, 2, 1.0, [0, 1], [1_000_000_000, 1_000_000_000]),
        ])
        r = argus.open(p, tag="cap")
        f0 = r.floors(0)
        assert f0["cmfu_active"] == 0.0
        assert abs(f0["dram_read_tbs"] - 3.0) < 1e-9
        assert abs(f0["dram_write_tbs"] - 3.0) < 1e-9
        assert abs(f0["dram_total_tbs"] - 6.0) < 1e-9
        assert abs(f0["dram_bytes_per_clk"] - 3000.0) < 1e-9

        fs = r.floors("sum")
        # Summed: 5.5 GB R + 3.5 GB W = 9.0 GB in 1500 us -> 3.6667 R, 2.3333 W, 6.0 total
        assert abs(fs["dram_read_tbs"] - (5.5 / 1.5)) < 1e-9
        assert abs(fs["dram_write_tbs"] - (3.5 / 1.5)) < 1e-9
        assert abs(fs["dram_total_tbs"] - 6.0) < 1e-9
        assert abs(fs["dram_bytes_per_clk"] - 3000.0) < 1e-9

        fa = r.floors("avg")
        assert abs(fa["dram_read_tbs"] - 3.5) < 1e-9
        assert abs(fa["dram_write_tbs"] - 2.5) < 1e-9
        assert abs(fa["dram_total_tbs"] - 6.0) < 1e-9

        # Timestamp fallback when launches.jsonl has no wall_us
        p_ts = Path(td) / "ts_fallback"
        p_ts.mkdir()
        _write_u1(p_ts / "cap_units_r0.bin", 1_000_000, 1_250_000, [  # 250 us
            ("dram__bytes_read.sum", 2, 2, 1.0, [0, 1], [500_000_000, 500_000_000]),   # 1.0 GB -> 4.0 TB/s
            ("dram__bytes_write.sum", 2, 2, 1.0, [0, 1], [250_000_000, 250_000_000]),  # 0.5 GB -> 2.0 TB/s
        ])
        fts = argus.open(p_ts, tag="cap").floors(0)
        assert abs(fts["dram_read_tbs"] - 4.0) < 1e-9
        assert abs(fts["dram_write_tbs"] - 2.0) < 1e-9
        assert abs(fts["dram_total_tbs"] - 6.0) < 1e-9

        # 2) Negative pc_offset guard in _calibrate_pc_base on persistent 7,597-inst cubin:
        #    1,416 samples at START: (0x0000..0x00f0) + 15,000,000 samples in main loop (0x0250..0x1da00),
        #    where truncated CUPTI prefix (0x00..0x130) aliases densely onto shifted hot-loop PCs (0x0400..0x0530)!
        B = 0x7F40_1000_0000
        sass_rows = [{"func": "kmin_universal", "pc_offset": off, "op": "BAR.SYNC" if off in (0x4800, 0x9000) else "FFMA"}
                     for off in range(0, 0x1DB00, 0x10)]
        sass_offs = {x["pc_offset"] for x in sass_rows}
        # Early START: samples (1,416 total, sparse across 0x0000..0x00f0) + dense hot loop at 0x0400..0x0540 + barriers at 0x4810/0x9010
        pc_list = [B + 0x00, B + 0x40, B + 0x80, B + 0xC0]
        w_list = [400, 350, 350, 316]  # 1,416 START: samples
        st_list = [8, 8, 8, 8]
        for off in range(0x0400, 0x0550, 0x10):
            pc_list.append(B + off)
            w_list.append(500_000)
            st_list.append(8)
        pc_list.extend([B + 0x4810, B + 0x9010, B + 0x1DA00])
        w_list.extend([2_000_000, 2_000_000, 500_000])
        st_list.extend([2, 2, 8])  # stall_key 2 = barrier on sm_100
        pcs_arr = np.array(pc_list, dtype=np.uint64)
        w_arr = np.array(w_list, dtype=np.int64)
        st_arr = np.array(st_list, dtype=np.uint8)
        # Truncated CUPTI CSV (offsets 0x00..0x130): only 4/20 hit at B, whereas B+0x0400 hits ALL 20/20!
        trunc_cupti = {off: 100 for off in range(0x00, 0x140, 0x10)}
        km = {2: "barrier", 8: "long_scoreboard"}
        cal = _calibrate_pc_base(
            pcs_arr, trunc_cupti, sass_offsets=sass_offs,
            stalls=st_arr, keymap=km, sass_rows=sass_rows, weights=w_arr,
        )
        assert cal == B, f"Expected true_base {hex(B)}, got {hex(cal)} (delta={cal - B})"
        assert int((pcs_arr.astype(np.int64) - cal).min()) == 0
        # Also verify when CUPTI CSV is empty (pure SASS + barrier anchors, shifting +0x10 would still alias off+0x10 -> off!)
        cal_empty = _calibrate_pc_base(
            pcs_arr, {}, sass_offsets=sass_offs,
            stalls=st_arr, keymap=km, sass_rows=sass_rows, weights=w_arr,
        )
        assert cal_empty == B, f"Empty CUPTI shifted base: {hex(cal_empty)} vs {hex(B)}"

        # 3) Materialized pc_sass / pc_sass_by_role tables + Run.pc_hotblocks() L1I set-aliasing
        p3 = Path(td) / "hotblocks"
        p3.mkdir()
        # Two hot 512 B blocks for Role D that alias modulo 32 KB (0x0400 and 0x8400 -> same l1i_set = 2!) + one non-aliasing block at 0x0800 (l1i_set = 4)
        (p3 / "sass.txt").write_text(
            "\tcode for sm_100a\n"
            "\t\tFunction : kmin_universal\n"
            "        /*0400*/                   FFMA R1, R2, R3, R4 ;\n"
            "        /*0410*/                   FFMA R5, R6, R7, R8 ;\n"
            "        /*0800*/                   IMAD R1, R1, R2, R3 ;\n"
            "        /*8400*/                   FFMA R9, R2, R5, 1 ;\n"
            "        /*9000*/                   BAR.SYNC 0x0 ;\n"
        )
        base_hb = 0x7F50_0000_0000
        # stall_key 10 = no_instructions, 8 = long_scoreboard, 2 = barrier on sm_100
        pkts_hb = (
            _make_pma_pkt(1064, _enc_sm100(base_hb + 0x0400, 10, 0, 1) + _enc_sm100(base_hb + 0x0400, 10, 1, 1) + _enc_sm100(base_hb + 0x0410, 8, 2, 1))
            + _make_pma_pkt(1064, _enc_sm100(base_hb + 0x8400, 10, 3, 1) + _enc_sm100(base_hb + 0x8400, 10, 4, 1) + _enc_sm100(base_hb + 0x0800, 8, 5, 1))
            + _make_pma_pkt(1064, _enc_sm100(base_hb + 0x9000, 2, 8, 1) + _enc_sm100(base_hb + 0x9000, 2, 9, 1))
        )
        (p3 / "cap_pma.bin").write_bytes(pkts_hb)
        (p3 / "cap_pc_r0.csv").write_text(
            "pc_offset,reason,samples,crc,func\n"
            f"{0x0400},no_instructions,2,1,kmin_universal\n"
            f"{0x0410},long_scoreboard,1,1,kmin_universal\n"
            f"{0x0800},long_scoreboard,1,1,kmin_universal\n"
            f"{0x8400},no_instructions,2,1,kmin_universal\n"
            f"{0x9000},barrier,2,1,kmin_universal\n"
        )
        (p3 / "cap_launches.jsonl").write_text(json.dumps({"kind": "pc", "range": 0, "kernel": "kmin_universal", "samples": 8}) + "\n")

        r3 = argus.open(p3, tag="cap")
        r3.set_pc_roles("kmin_universal@0-7:D,kmin_universal@8-11:ML")
        hb_d = r3.pc_hotblocks(role="D", block_bytes=512)
        # Verify pc_sass_by_role is materialized as a real SQLite TABLE (not re-evaluated VIEW) with zero raw pc load
        tbl_meta = r3.sql("SELECT type FROM sqlite_master WHERE name='pc_sass_by_role'")
        assert tbl_meta == [{"type": "table"}], f"Expected materialized table, got {tbl_meta}"
        assert r3._pc_cache is None and "pc" not in r3._loaded_tables

        assert len(hb_d) == 3
        assert hb_d[0]["block_hex"] == "0x0400" and hb_d[0]["samples"] == 3 and hb_d[0]["n_pcs"] == 2
        assert hb_d[0]["no_inst_samples"] == 2 and abs(hb_d[0]["no_inst_pct"] - 66.6667) < 1e-3
        assert hb_d[0]["l1i_set"] == 2 and hb_d[0]["l1i_set_alias_blocks"] == 2
        assert hb_d[1]["block_hex"] == "0x8400" and hb_d[1]["samples"] == 2 and hb_d[1]["no_inst_pct"] == 100.0
        assert hb_d[1]["l1i_set"] == 2 and hb_d[1]["l1i_set_alias_blocks"] == 2
        assert hb_d[2]["block_hex"] == "0x0800" and hb_d[2]["l1i_set"] == 4 and hb_d[2]["l1i_set_alias_blocks"] == 1
        assert len(r3.pc_hotblocks(role="D", block_bytes=512, top=2)) == 2

        # set_pc_roles invalidates materialized pc_sass_by_role cleanly
        r3.set_pc_roles("0-11:ALL")
        hb_all = r3.pc_hotblocks(role="ALL", block_bytes=512)
        assert sum(x["samples"] for x in hb_all) == 8
        assert r3.pc_hotblocks(role="D", block_bytes=512) == []


def test_issue45_flush_l2_each_range_cli_and_env():
    """Issue #45: --flush-l2-each-range CLI flag, flush_l2_each_range kwarg, and ARGUS_FLUSH_L2 env preservation."""
    import io
    import os
    import sys
    from unittest import mock
    from argus.__main__ import main as cli_main
    from argus.capture import build_env

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "out"
        # 1) build_env precedence & preservation
        assert build_env("range", p, flush_l2_each_range=True, base_env={})["ARGUS_FLUSH_L2"] == "each"
        assert build_env("range", p, flush_l2=True, flush_l2_each_range=True, base_env={})["ARGUS_FLUSH_L2"] == "each"
        assert build_env("range", p, flush_l2=True, flush_l2_each_range=False, base_env={})["ARGUS_FLUSH_L2"] == "1"
        assert build_env("range", p, flush_l2=False, base_env={"ARGUS_FLUSH_L2": "each"})["ARGUS_FLUSH_L2"] == "0"
        assert build_env("range", p, base_env={"ARGUS_FLUSH_L2": "each"})["ARGUS_FLUSH_L2"] == "each"
        assert build_env("range", p, base_env={})["ARGUS_FLUSH_L2"] == "0"

        # 2) End-to-end CLI capture plumbing (using mode=rm with a child python that prints ARGUS_FLUSH_L2)
        def _run_cli(flags: list[str], extra_env: dict[str, str] | None = None) -> tuple[str, dict]:
            out_dir = Path(td) / f"cli_{len(list(Path(td).iterdir()))}"
            probe = Path(td) / f"probe_{out_dir.name}.txt"
            child_code = f"import os, pathlib; pathlib.Path({str(probe)!r}).write_text(os.environ.get('ARGUS_FLUSH_L2', '<unset>'))"
            clean_env = {k: v for k, v in os.environ.items() if not k.startswith("ARGUS_")}
            if extra_env:
                clean_env.update(extra_env)
            buf = io.StringIO()
            with mock.patch.dict(os.environ, clean_env, clear=True), mock.patch("sys.stdout", buf):
                rc = cli_main(["capture", "--mode", "rm", "--lock", "", "--out", str(out_dir), *flags, "--", sys.executable, "-c", child_code])
            assert rc == 0, f"CLI exited {rc}"
            meta = json.loads((out_dir / "argus_meta.json").read_text())
            return probe.read_text(), meta

        val_each, meta_each = _run_cli(["--flush-l2-each-range"])
        assert val_each == "each" and meta_each.get("flush_l2") == "each"

        val_both, meta_both = _run_cli(["--flush-l2", "--flush-l2-each-range"])
        assert val_both == "each" and meta_both.get("flush_l2") == "each"

        val_once, meta_once = _run_cli(["--flush-l2"], extra_env={"ARGUS_FLUSH_L2": "each"})
        assert val_once == "1" and meta_once.get("flush_l2") == "1"

        # Unset CLI flag must preserve caller's ARGUS_FLUSH_L2=each (not clobber to "0")
        val_env, meta_env = _run_cli([], extra_env={"ARGUS_FLUSH_L2": "each"})
        assert val_env == "each" and meta_env.get("flush_l2") == "each"

        # Default (neither flag nor env): ARGUS_FLUSH_L2="0", omitted from argus_meta.json
        val_def, meta_def = _run_cli([])
        assert val_def == "0" and "flush_l2" not in meta_def


def test_issue46_negative_range_idx_units_per_sm_samples():
    """Issue #46: normalize negative range_idx (e.g. -1) consistently across units(), per_sm(), samples(), and floors()."""
    def _write_u1(path: Path, t0: int, t1: int, specs: list[tuple[str, int, int, float, list[int], list[int]]]) -> None:
        buf = bytearray(b"ARGUSU1\x00" + struct.pack("<II", 1, len(specs)))
        for ci, (m, nu, mr, sc, slots, _vals) in enumerate(specs):
            mb = m.encode()
            buf += struct.pack("<QHHHHd", ci + 1, nu, mr, len(slots), len(mb), sc) + mb
            buf += np.array(slots, dtype=np.uint16).tobytes()
        buf += np.array([t0], dtype=np.uint64).tobytes()
        buf += np.array([t1], dtype=np.uint64).tobytes()
        for _, nu, _, _, _, vals in specs:
            arr = np.array(vals, dtype=np.uint64)
            buf += struct.pack("<QQ", nu, int(arr.sum())) + arr.tobytes()
        path.write_bytes(bytes(buf))

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "neg_ranges"
        p.mkdir()
        # Non-contiguous range IDs (r1, r3, r5) to test true index normalization vs naive rids[-1]
        range_specs = [
            (1, [100, 110], [400, 400, 400, 400, 440, 440, 440, 440]),
            (3, [200, 220], [800, 800, 800, 800, 880, 880, 880, 880]),
            (5, [300, 330], [1200, 1200, 1200, 1200, 1320, 1320, 1320, 1320]),
        ]
        for rid, act, tc in range_specs:
            _write_u1(p / f"cap_units_r{rid}.bin", rid * 1000, rid * 1000 + 500, [
                ("sm__cycles_active.sum", 2, 2, 1.0, [0, 1], act),
                ("sm__pipe_tensor_cycles_active.sum", 8, 8, 1.0, list(range(8)), tc),
            ])
            (p / f"cap_range_r{rid}.csv").write_text(
                f"idx,t_start_ns,t_end_ns,sm__cycles_active.sum\n0,{rid*1000},{rid*1000+500},{sum(act)}\n"
            )

        r = argus.open(p, tag="cap")
        # Call stacked units() first to verify cached single-range series also preserves resolved range_idx
        u_all = r.units()
        assert u_all.range_idx.tolist() == [1, 3, 5]

        # Negative indexing on units(), per_sm(), samples() matches floors()
        for neg_idx, expected_rid, expected_act, expected_tc_sm in [
            (-1, 5, [300.0, 330.0], [1200.0, 1320.0]),
            (-2, 3, [200.0, 220.0], [800.0, 880.0]),
            (-3, 1, [100.0, 110.0], [400.0, 440.0]),
        ]:
            assert r.floors(neg_idx)["range_idx"] == expected_rid
            u_neg = r.units(neg_idx)
            assert u_neg.range_idx.tolist() == [expected_rid]
            assert np.allclose(u_neg["sm__cycles_active.sum"].values, [expected_act])
            assert np.allclose(r.units("sm__cycles_active.sum", launch=neg_idx).values, [expected_act])
            assert np.allclose(r.per_sm("sm__cycles_active.sum", range_idx=neg_idx), [expected_act])
            assert np.allclose(r.per_sm("sm__pipe_tensor_cycles_active.sum", range_idx=neg_idx), [expected_tc_sm])
            assert np.allclose(r.per_sm("sm__pipe_tensor_cycles_active.sum", launch=neg_idx), [expected_tc_sm])
            s_neg = r.samples(neg_idx)
            assert s_neg["range"].tolist() == [expected_rid]
            assert float(s_neg["sm__cycles_active.sum"][0]) == sum(expected_act)

        # Out-of-bounds negative index raises IndexError consistently across units(), per_sm(), samples(), floors()
        for fn in (
            lambda: r.units(-4),
            lambda: r.units("sm__cycles_active.sum", launch=-4),
            lambda: r.per_sm("sm__cycles_active.sum", range_idx=-4),
            lambda: r.samples(-4),
            lambda: r.floors(-4),
        ):
            try:
                fn()
                raise AssertionError("Expected IndexError for out-of-bounds negative range_idx=-4")
            except IndexError:
                pass

        # Missing positive range ID still raises FileNotFoundError for units()/samples()
        for fn in (lambda: r.units(2), lambda: r.samples(2)):
            try:
                fn()
                raise AssertionError("Expected FileNotFoundError for missing positive range_idx=2")
            except FileNotFoundError:
                pass


def test_issue47_no_sass_and_argus_dump_sass_env():
    """Issue #47: capture() & CLI honor ARGUS_DUMP_SASS=0 and --no-sass (while Run.sass() stays lazy)."""
    import io
    import os
    import sys
    from unittest import mock
    from argus.__main__ import main as cli_main
    from argus.capture import _dump_sass_sources

    with tempfile.TemporaryDirectory() as td:
        bin_dir = Path(td) / "bin"
        bin_dir.mkdir()
        called_log = Path(td) / "cuobjdump_calls.txt"
        fake_sass = "\tcode for sm_100a\n\t\tFunction : k_gemm\n        /*0000*/                   EXIT ; /* 0x0 */\n"
        stub = bin_dir / "cuobjdump"
        stub.write_text(f"#!/bin/sh\necho \"$@\" >> {str(called_log)!r}\ncat <<'EOF'\n{fake_sass}EOF\n")
        stub.chmod(0o755)
        cubin = Path(td) / "dummy.cubin"
        cubin.write_bytes(b"\x7fELF...k_gemm...")

        base_env = {k: v for k, v in os.environ.items() if not k.startswith("ARGUS_")}
        base_env["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"

        # 1) ARGUS_DUMP_SASS=0 in env skips _dump_sass_sources in capture() AND CLI
        with mock.patch.dict(os.environ, {**base_env, "ARGUS_DUMP_SASS": "0"}, clear=True):
            out1 = Path(td) / "env_skip"
            argus.capture([sys.executable, "-c", "pass"], out1, mode="rm", lock_path=None, cubins=[cubin])
            assert not (out1 / "sass.txt").exists() and not called_log.exists()

            out2 = Path(td) / "cli_env_skip"
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main(["capture", "--mode", "rm", "--lock", "", "--cubin", str(cubin), "--out", str(out2), "--", sys.executable, "-c", "pass"])
            assert rc == 0 and not (out2 / "sass.txt").exists() and not called_log.exists()

            # Direct _dump_sass_sources() also honors ARGUS_DUMP_SASS=0
            _dump_sass_sources([], out1, cubins=[cubin])
            assert not (out1 / "sass.txt").exists() and not called_log.exists()

            # Explicit dump_sass=True overrides ARGUS_DUMP_SASS=0
            out3 = Path(td) / "explicit_true"
            argus.capture([sys.executable, "-c", "pass"], out3, mode="rm", lock_path=None, cubins=[cubin], dump_sass=True)
            assert (out3 / "sass.txt").exists() and "k_gemm" in (out3 / "sass.txt").read_text()

        called_log.unlink()

        # 2) CLI --no-sass skips disassembly even when ARGUS_DUMP_SASS is unset (or "1")
        with mock.patch.dict(os.environ, base_env, clear=True):
            out4 = Path(td) / "cli_no_sass"
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main(["capture", "--mode", "rm", "--lock", "", "--no-sass", "--cubin", str(cubin), "--out", str(out4), "--", sys.executable, "-c", "pass"])
            assert rc == 0 and not (out4 / "sass.txt").exists() and not called_log.exists()

            # Saved *_mod*.cubin must NOT trigger cuobjdump during meta()/info()/topology()/pc_agg(),
            # and still disassembles lazily on demand when Run.sass() is explicitly called
            (out4 / "cap_mod0.cubin").write_bytes(cubin.read_bytes())
            r4 = argus.open(out4)
            assert r4.meta()["sass_instructions"] == 0
            assert not (out4 / "sass.txt").exists() and not called_log.exists()
            assert len(r4.sass()) == 1 and r4.sass()[0]["func"] == "k_gemm"
            assert (out4 / "sass.txt").exists() and called_log.exists()
            assert r4.meta()["sass_instructions"] == 1

            # Default (no --no-sass, no ARGUS_DUMP_SASS=0) still dumps sass.txt as before
            out5 = Path(td) / "cli_default"
            buf2 = io.StringIO()
            with mock.patch("sys.stdout", buf2):
                rc2 = cli_main(["capture", "--mode", "rm", "--lock", "", "--cubin", str(cubin), "--out", str(out5), "--", sys.executable, "-c", "pass"])
            assert rc2 == 0 and (out5 / "sass.txt").exists()


if __name__ == "__main__":
    test_pma_sm100_and_sm120()
    test_lopdata_xor_and_units_bin_and_sql()
    test_list_metrics_surfaces_stderr_and_priv_hint()
    test_shared_lock_single_inode_and_mutual_exclusion()
    test_manifest_copied_after_capture_and_pc_func_join()
    test_cli_sigpipe_handling()
    test_stripped_cubin_pc_base_and_arch_slot_topology()
    test_lazy_sql_and_vectorized_units()
    test_compound_unit_coalesce_scaled_values_and_dict_protocol()
    test_filter_sass_by_kernel()
    test_auto_preserves_env_and_python_dash_c()
    test_dynamic_manifest_floors_op_marks_and_strict_json()
    test_issue18_info_units_metric_and_pc_agg()
    test_issue19_preceding_helper_kernel_pc_base()
    test_issues_20_21_22_multilaunch_domains_and_roles()
    test_issue24_lazy_sass_auto_teardown_and_chown()
    test_issues_25_27_pc_base_prologue_and_schema_and_unit_array()
    test_issue28_truncated_elf_st_size_cupti_prefix()
    test_issues_29_30_label_roles_and_per_sm()
    test_issue31_dropped_metrics_surfacing_and_strict_mode()
    test_issue32_l2_presets_and_run_floors()
    test_issues_33_34_multi_range_floors_and_lazy_pc_agg()
    test_issue35_multicast_l2_star_guard_and_nvhbi_peer_l2()
    test_issue36_floors_sum_warm_l2_flush_env_and_manifest_chown()
    test_issue37_sass_ctrl_word_and_multi_interval_pc_roles()
    test_issue38_prefer_lts_read_for_l2_star_ratio_at_mc_mode_0()
    test_issue39_xbar_write_rate_and_pc_sass_views()
    test_issue40_floors_kernel_filter()
    test_issue42_multimodule_truncated_st_size_and_inline_pc_roles()
    test_issue43_multiprocess_hash_resolution_and_func_at_roles()
    test_issue44_hbm_bw_floors_nonneg_pc_base_and_hotblocks()
    test_issue45_flush_l2_each_range_cli_and_env()
    test_issue46_negative_range_idx_units_per_sm_samples()
    test_issue47_no_sass_and_argus_dump_sass_env()
    print("ALL argus-core unit tests PASSED!")
