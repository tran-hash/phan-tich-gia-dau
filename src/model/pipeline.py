import pandas as pd
from config import Config, LABELS
from src.model.features import calculate_features, calculate_forward_returns
from src.model.regime_model import classify_regime, regime_summary
from src.model.strategy import generate_signals
from src.model.backtest import run_backtest
from src.model.metrics import calculate_metrics


def build_model(df, cfg=Config()):
    return generate_signals(classify_regime(calculate_forward_returns(calculate_features(df, cfg)), cfg))


def select_period(model, start=None, end=None):
    mask = pd.Series(True, index=model.index)
    if start is not None:
        mask &= model.price_date.ge(pd.Timestamp(start))
    if end is not None:
        mask &= model.price_date.le(pd.Timestamp(end))
    return model.loc[mask].copy().reset_index(drop=True)


def evaluate(model, cfg=Config(), start=None, end=None, common_warmup=104):
    # Giữ cùng mốc khởi đầu cho mọi cấu hình (số báo cáo hợp lệ và số tuần giá).
    ready = (model.net_position_ratio.notna().cumsum() >= max(common_warmup, cfg.window)) & (
        model.close.notna().cumsum() >= max(common_warmup, cfg.ma)
    )
    if not ready.any():
        raise ValueError("Không đủ dữ liệu khởi tạo mô hình.")
    first = model.loc[ready, "price_date"].iloc[0]
    start = max(pd.Timestamp(start), first) if start is not None else first
    period = select_period(model, start, end)
    # Nhãn forward chỉ tính trong kỳ đánh giá, không nhìn sang tập kế tiếp.
    period = calculate_forward_returns(period)
    curves = []
    trades = []
    rows = []
    for s in LABELS:
        curve, trade = run_backtest(period, s, cfg)
        rows.append(calculate_metrics(curve, trade, s, cfg.risk_free))
        curves.append(curve.assign(strategy=s))
        trades.append(trade)
    trade_tables = [x for x in trades if not x.empty]
    return {
        "period": period,
        "metrics": pd.DataFrame(rows),
        "curves": pd.concat(curves, ignore_index=True),
        "trades": pd.concat(trade_tables, ignore_index=True) if trade_tables else trades[0],
        "regimes": regime_summary(period),
    }
