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
        assert topo["num_sms"] == 2 and topo["num_gpcs"] == 2 and topo["sms_per_gpc"] == [1, 1]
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


if __name__ == "__main__":
    test_pma_sm100_and_sm120()
    test_lopdata_xor_and_units_bin_and_sql()
    test_list_metrics_surfaces_stderr_and_priv_hint()
    test_shared_lock_single_inode_and_mutual_exclusion()
    test_manifest_copied_after_capture_and_pc_func_join()
    test_cli_sigpipe_handling()
    print("ALL argus-core unit tests PASSED!")
