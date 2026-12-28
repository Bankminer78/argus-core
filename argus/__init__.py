"""Argus -- minimal, general GPU hardware telemetry primitives for Hopper (sm_90) & Blackwell (sm_100/120)."""
from .run import Run, open
from .capture import capture, list_metrics, native_dir
from .pma import decode_pma, raw_pma_packets, infer_topology
from .lopdata import decode_units_bin, decode_lopdata_xor, UnitSeries, UnitCounter

__all__ = [
    "Run", "open", "capture", "list_metrics", "native_dir",
    "decode_pma", "raw_pma_packets", "infer_topology",
    "decode_units_bin", "decode_lopdata_xor", "UnitSeries", "UnitCounter",
]
