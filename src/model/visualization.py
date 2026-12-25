"""Biểu đồ PNG cho báo cáo."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import LABELS, REGIMES


def export_figures(model, result, out, source_label):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.suptitle(source_label, fontsize=10, color="#444444")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    d = model
    x = d.price_date
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, d.close, label="WTI")
    ax.plot(x, d.ma, label="MA")
    if "brent_close" in d:
        ax.plot(x, d.brent_close, label="Brent", alpha=0.65)
    ax.set_ylabel("USD/barrel")
    ax.legend()
    save(fig, "01_price_ma")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(d.weekly_return.dropna() * 100, bins=35)
    ax.set_xlabel("Weekly return (%)")
    save(fig, "02_return_distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, d.volatility_13w * 100)
    ax.set_ylabel("Annualized volatility (%)")
    save(fig, "03_volatility")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, d.long, label="Long")
    ax.plot(x, d.short, label="Short")
    ax.legend()
    ax.set_ylabel("Contracts")
    save(fig, "04_cot_positions")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, d.net_position_ratio * 100)
    ax.set_ylabel("NPR (%)")
    save(fig, "05_npr")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, d.position_percentile * 100)
    ax.axhline(80, ls="--")
    ax.axhline(20, ls="--")
    ax.set_ylabel("Percentile (%)")
    save(fig, "06_percentile")
    fig, ax = plt.subplots(figsize=(10, 4))
    d.regime.value_counts().reindex(REGIMES, fill_value=0).plot.bar(ax=ax)
    ax.tick_params(axis="x", rotation=20)
    save(fig, "07_regime_counts")
    tab = result["regimes"]
    t = tab.pivot(index="regime", columns="horizon", values="mean_return") * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    t.plot.bar(ax=ax)
    ax.set_ylabel("Mean forward return (%)")
    ax.tick_params(axis="x", rotation=20)
    save(fig, "08_forward_returns")
    fig, ax = plt.subplots(figsize=(10, 4))
    t = tab.pivot(index="regime", columns="horizon", values="hit_rate") * 100
    t.plot.bar(ax=ax)
    ax.set_ylabel("Positive return rate (%)")
    ax.tick_params(axis="x", rotation=20)
    save(fig, "09_hit_rates")
    fig, ax = plt.subplots(figsize=(10, 4))
    p = result["period"]
    groups = [p.loc[p.regime.eq(r), "forward_return_4w"].dropna() * 100 for r in REGIMES]
    ax.boxplot(groups, tick_labels=REGIMES)
    ax.tick_params(axis="x", rotation=20)
    ax.set_ylabel("4-week return (%)")
    save(fig, "10_forward_boxplot")
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, g in result["curves"].groupby("strategy"):
        ax.plot(g.price_date, g.equity, label=k + " " + LABELS[k])
    ax.axhline(1, color="gray", ls=":")
    ax.set_ylabel("Equity multiple")
    ax.legend(fontsize=8)
    save(fig, "11_equity_curves")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, d.close, label="WTI")
    ax.plot(x, d.ma, label="MA")
    sig = d[d.M4]
    ax.scatter(sig.price_date, sig.close, s=15, label="M4 signal")
    ax.legend()
    save(fig, "12_signals")
    fig, ax = plt.subplots(figsize=(10, 4))
    for k, g in result["curves"].groupby("strategy"):
        ax.plot(g.price_date, (g.equity / g.equity.cummax().clip(lower=1) - 1) * 100, label=k)
    ax.set_ylabel("Drawdown (%)")
    ax.legend()
    save(fig, "13_drawdown")
