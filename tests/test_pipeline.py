import numpy as np
import pandas as pd
import pytest
from config import Config, REGIMES, DATA
from src.data.data_loader import validate_data, prepare_weekly, load_data
from src.model.pipeline import build_model, evaluate
from src.model.backtest import run_backtest
from src.model.sensitivity import sensitivity_analysis
from src.model.analysis_summary import strategy_diagnostics, backtest_commentary, sensitivity_summary
from src.model.features import calculate_features
from src.model.regime_model import classify_regime


@pytest.fixture
def data():
    return load_data(DATA / "weekly_dataset.csv")


def test_input_and_all_regimes(data):
    assert len(data) == 885 and data.cot_date.notna().sum() == 827
    m = build_model(data)
    assert set(REGIMES).issubset(set(m.regime))
    assert (m.loc[m.net_position_ratio.notna().cumsum() < 104, "regime"] == "unavailable").all()


def test_no_future_features(data):
    full = build_model(data)
    prefix = build_model(data.iloc[:300])
    cols = ["net_position_ratio", "npr_change", "position_percentile", "ma", "regime", "M4"]
    pd.testing.assert_frame_equal(full.loc[:299, cols], prefix[cols])


def test_rank(data):
    f = calculate_features(data)
    x = f.net_position_ratio.dropna().iloc[:104]
    i = x.index[-1]
    assert f.loc[i, "position_percentile"] == pytest.approx(x.rank(pct=True).iloc[-1])
    assert f.loc[: i - 1, "position_percentile"].isna().all()


def test_boundaries_and_missing():
    d = pd.DataFrame(
        {
            "position_percentile": [0.81, 0.81, 0.19, 0.19, 0.8, 0.2, np.nan, 0.9],
            "npr_change": [0.1, -0.1, -0.1, 0.1, 0.1, -0.1, 0.1, 0.0],
        }
    )
    assert classify_regime(d).regime.tolist() == REGIMES[:4] + [
        "neutral",
        "neutral",
        "unavailable",
        "neutral",
    ]


def test_reject_future_release(data):
    i = data.cot_date.first_valid_index()
    data.loc[i, "release_date"] = data.loc[i, "price_date"] + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="release_date"):
        validate_data(data)


def test_reject_missing_week(data):
    with pytest.raises(ValueError, match="liên tục"):
        validate_data(data.drop(4))


def test_missing_cot_not_forward_filled(data):
    good = data.cot_date.notna()
    i = good[
        good & good.shift(1, fill_value=False) & good.shift(-1, fill_value=False) & (data.index >= 200)
    ].index[0]
    data.loc[i, ["cot_date", "release_date", "long", "short", "open_interest"]] = np.nan
    m = build_model(validate_data(data))
    assert m.loc[i, "regime"] == "unavailable"
    assert not m.loc[i, "M4"]
    assert m.loc[i + 1, "npr_change"] == pytest.approx(
        m.loc[i + 1, "net_position_ratio"] - m.loc[i - 1, "net_position_ratio"]
    )


def test_backtest_exact_and_nonoverlap():
    d = pd.DataFrame(
        {
            "price_date": pd.date_range("2020-01-03", periods=10, freq="W-FRI"),
            "close": [100, 100, 110, 120, 100, 100, 105, 110, 100, 100],
            "M4": True,
        }
    )
    cfg = Config(hold=2, cost_bps=10)
    curve, t = run_backtest(d, "M4", cfg)
    assert t.entry_date.iloc[0] == d.price_date.iloc[1]
    assert t.exit_date.iloc[0] == d.price_date.iloc[3]
    assert t.net_return.iloc[0] == pytest.approx(0.999**2 * 1.2 - 1)
    assert curve.equity.iloc[-1] == pytest.approx((1 + t.net_return).prod())
    assert (t.entry_date.iloc[1:].to_numpy() > t.exit_date.iloc[:-1].to_numpy()).all()


def test_zero_trade_and_negative_price(data):
    m = build_model(data).iloc[200:220].copy()
    m["M4"] = False
    curve, t = run_backtest(m, "M4")
    assert t.empty and (curve.equity == 1).all()
    m.iloc[0, m.columns.get_loc("close")] = -10
    with pytest.raises(ValueError, match="Giá <= 0"):
        run_backtest(m, "M4")


def test_all_strategies_and_holdout(data):
    r = evaluate(build_model(data), start="2023-01-01", end="2025-12-31")
    assert len(r["metrics"]) == 5 and r["period"].forward_return_8w.tail(8).isna().all()
    assert r["trades"].exit_date.max() <= pd.Timestamp("2025-12-31")
    assert r["curves"].groupby("strategy").size().nunique() == 1


def test_sensitivity_common_period(data):
    s = sensitivity_analysis(data, Config(), "2021-01-01", "2022-12-31")
    assert len(s) == 48
    assert set(s.window) == {52, 104} and set(s.hold) == {2, 4, 8}
    assert s.groupby("strategy").size().to_dict() == {"M1": 12, "M2": 12, "M3": 12, "M4": 12}
    assert not s.duplicated(["strategy", "window", "threshold", "hold"]).any()
    assert (s.period_start == pd.Timestamp("2021-01-01")).all()
    assert (s.period_end <= pd.Timestamp("2022-12-31")).all()
    inactive = s.loc[s.strategy.isin(["M1", "M4"])]
    assert inactive.trades.eq(0).all() and inactive.sharpe.isna().all()
    assert inactive.status.eq("Không phát sinh giao dịch").all()
    assert s.loc[s.strategy.isin(["M2", "M3"]), "trades"].gt(0).all()
    assert sensitivity_summary(s)["active"] == 24
    fixed = s.loc[(s.window == 104) & (s.threshold == 0.8) & (s.hold == 4)].set_index("strategy")
    expected = evaluate(build_model(data), start="2021-01-01", end="2022-12-31")["metrics"].set_index(
        "strategy"
    )
    for c in ["trades", "win_rate", "cumulative_return", "max_drawdown", "sharpe"]:
        np.testing.assert_allclose(
            fixed.loc[["M1", "M2", "M3", "M4"], c], expected.loc[["M1", "M2", "M3", "M4"], c], equal_nan=True
        )


def test_sensitivity_development(data):
    s = sensitivity_analysis(data, Config(), None, "2020-12-31")
    assert len(s) == 48 and s.trades.gt(0).all()
    assert s.period_start.nunique() == 1 and s.period_end.max() <= pd.Timestamp("2020-12-31")
    assert sensitivity_summary(s)["active"] == 48


def test_diagnostics_latest_2026(data):
    r = evaluate(build_model(data), start="2026-01-01", end="2026-12-11")
    diagnostic = strategy_diagnostics(r).set_index("strategy")
    assert diagnostic.loc["M4", "signals"] == 0 and diagnostic.loc["M4", "trades"] == 0
    assert diagnostic.loc["M4", "status"] == "Không phát sinh giao dịch"
    assert "68.27%" in diagnostic.loc["M4", "reason"]
    assert "Không phát sinh giao dịch" in " ".join(backtest_commentary(r))
    assert r["metrics"].set_index("strategy").loc["M4", "cumulative_return"] == 0


def test_prepare_weekly_uses_publication_date():
    dates = pd.date_range("2024-01-05", periods=4, freq="W-FRI")
    prices = pd.DataFrame({"price_date": dates, "close": [70, 71, 72, 73]})
    cot = pd.DataFrame(
        {
            "cot_date": ["2024-01-02", "2024-01-09"],
            "release_date": ["2024-01-08", "2024-01-12"],
            "long": [20, 25],
            "short": [10, 12],
            "open_interest": [100, 100],
        }
    )
    d = prepare_weekly(prices, cot)
    assert pd.isna(d.loc[0, "long"])
    assert d.loc[1, "long"] == 25
    assert pd.isna(d.loc[2, "long"])
