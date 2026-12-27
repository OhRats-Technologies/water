"""Water: Fisher-weighted reverse water-filling allocation with ECTCQ-rANS coding."""
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # read when a Triton kernel compiles

__all__ = [
    "RATE_MSE",
    "codec_mse_for_rate",
    "everett_uniform_gain_pct",
    "gaussian_shannon_mse",
    "interp_operating_point_mse",
    "kkt_moe_dense_rate_gap",
    "mse_to_snr_db",
    "pinsker_top1_lower_bound",
    "predict_decode_tok_s",
    "shannon_gap_db",
    "weighted_shannon_gap_db",
]


def __getattr__(name: str):
    if name in __all__:
        from water.planning import rd_math

        return getattr(rd_math, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
