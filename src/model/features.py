"""Chỉ dùng lịch sử đến tuần t để tạo đặc trưng; forward return chỉ dùng đánh giá."""

import numpy as np
from config import Config


def calculate_features(df, cfg=Config()):
    out = df.copy()
    out["net_position"] = out.long - out.short
    out["net_position_ratio"] = out.net_position / out.open_interest
    valid = out.net_position_ratio.dropna()
    out["npr_change"] = valid.diff().reindex(out.index)
    # Percentile rank trung bình nếu trùng, tương đương Series.rank(pct=True).
    out["position_percentile"] = (
        valid.rolling(cfg.window, min_periods=cfg.window).rank(method="average", pct=True).reindex(out.index)
    )
    out["ma"] = out.close.rolling(cfg.ma, min_periods=cfg.ma).mean()
    out["above_ma"] = out.close.gt(out.ma) & out.ma.notna()
    prev = out.close.shift(1)
    out["weekly_return"] = (out.close / prev - 1).where((prev > 0) & (out.close > 0))
    out["volatility_13w"] = out.weekly_return.rolling(13).std() * np.sqrt(52)
    return out


def calculate_forward_returns(df, horizons=(1, 2, 4, 8)):
    out = df.copy()
    for h in horizons:
        p = out.close.shift(-h)
        out[f"forward_return_{h}w"] = (p / out.close - 1).where((out.close > 0) & (p > 0))
    return out
