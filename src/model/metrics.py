import numpy as np


def calculate_metrics(curve, trades, strategy, risk_free=0.0):
    eq = curve.equity.astype(float)
    # Vốn trước giao dịch = 1; chi phí mua benchmark ngay tại mốc đầu tiên.
    peak = eq.cummax().clip(lower=1)
    r = eq.pct_change().dropna()
    if len(r):
        r.iloc[0] = eq.iloc[1] - 1  # bao gồm phí mua tại mốc đầu
    rf = (1 + risk_free) ** (1 / 52) - 1
    sharpe = (r.mean() - rf) / r.std() * np.sqrt(52) if len(r) > 1 and r.std() > 1e-12 else np.nan
    years = (curve.price_date.iloc[-1] - curve.price_date.iloc[0]).days / 365.25
    x = trades.net_return
    return {
        "strategy": strategy,
        "trades": len(x) if strategy != "M0" else np.nan,
        "win_rate": (x > 0).mean() if len(x) else np.nan,
        "average_return": x.mean(),
        "median_return": x.median(),
        "cumulative_return": eq.iloc[-1] - 1,
        "max_drawdown": (eq / peak - 1).min(),
        "sharpe": sharpe,
        "cagr": eq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        "exposure": curve.exposed.iloc[1:].mean(),
    }
