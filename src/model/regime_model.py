import numpy as np
import pandas as pd
from config import Config, REGIMES


def classify_regime(df, cfg=Config()):
    out = df.copy()
    p = out.position_percentile
    d = out.npr_change
    hi = p > cfg.threshold
    lo = p < (1 - cfg.threshold)
    out["regime"] = np.select(
        [p.isna() | d.isna(), hi & (d > 0), hi & (d < 0), lo & (d < 0), lo & (d > 0)],
        ["unavailable", "bullish_buildup", "bullish_unwind", "bearish_buildup", "bearish_unwind"],
        default="neutral",
    )
    return out


def regime_summary(df, horizons=(1, 2, 4, 8)):
    rows = []
    for r in REGIMES:
        for h in horizons:
            col = f"forward_return_{h}w"
            x = df.loc[df.regime.eq(r), col].dropna()
            rows.append(
                {
                    "regime": r,
                    "horizon": h,
                    "count": len(x),
                    "mean_return": x.mean(),
                    "median_return": x.median(),
                    "hit_rate": (x > 0).mean() if len(x) else np.nan,
                    "std_return": x.std(),
                }
            )
    return pd.DataFrame(rows)
