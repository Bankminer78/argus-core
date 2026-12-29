"""Argus -- minimal, general GPU hardware telemetry primitives for Hopper (sm_90) & Blackwell (sm_100/120)."""
from .run import Run, decode_sass_ctrl, open
from .capture import METRIC_PRESETS, capture, flush_l2, list_metrics, native_dir, resolve_metrics
from .pma import decode_pma, decode_pma_agg, raw_pma_packets, infer_topology
from .lopdata import decode_units_bin, decode_lopdata_xor, UnitSeries, UnitCounter

__all__ = [
    "Run", "open", "decode_sass_ctrl", "capture", "flush_l2", "list_metrics", "native_dir", "METRIC_PRESETS", "resolve_metrics",
    "decode_pma", "decode_pma_agg", "raw_pma_packets", "infer_topology",
    "decode_units_bin", "decode_lopdata_xor", "UnitSeries", "UnitCounter",
]
