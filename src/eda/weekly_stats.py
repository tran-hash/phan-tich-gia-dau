"""EDA theo ý tưởng bài Medium, điều chỉnh từ tần suất ngày sang tuần."""

import pandas as pd
import numpy as np


def descriptive(df):
    r = df.weekly_return.dropna()
    monthly = df.set_index("price_date").close.groupby(df.price_date.dt.to_period("M").to_numpy()).last()
    mret = (monthly / monthly.shift(1) - 1).where((monthly > 0) & (monthly.shift(1) > 0)).dropna()
    season = (
        pd.DataFrame({"month": mret.index.month, "return": mret.values})
        .groupby("month")["return"]
        .agg(mean="mean", count="count", positive_rate=lambda x: (x > 0).mean())
        .reset_index()
    )
    extremes = pd.DataFrame(
        [
            {
                "threshold": x,
                "count": int((r.abs() > x).sum()),
                "probability": (r.abs() > x).mean() if len(r) else np.nan,
            }
            for x in [0.01, 0.03, 0.05]
        ]
    )
    maxmin = (
        pd.DataFrame(
            [
                {"type": "max", "date": df.loc[r.idxmax(), "price_date"], "return": r.max()},
                {"type": "min", "date": df.loc[r.idxmin(), "price_date"], "return": r.min()},
            ]
        )
        if len(r)
        else pd.DataFrame(columns=["type", "date", "return"])
    )
    return {
        "summary": df[["close", "weekly_return", "volatility_13w"]].describe(),
        "extremes": extremes,
        "seasonality": season,
        "maxmin": maxmin,
    }
