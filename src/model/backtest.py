"""Mô phỏng long/cash 1x theo giá tuần; không phải P&L hợp đồng tương lai.
Tín hiệu t -> vào tại giá đóng cửa tuần t+1 -> thoát sau H tuần. Không chồng lấn.
Chi phí mỗi chiều là tỷ lệ vốn, mark-to-market mỗi tuần; không lãi tiền mặt.
"""

import pandas as pd
import numpy as np
from config import Config

TRADE_COLS = [
    "strategy",
    "signal_date",
    "entry_date",
    "exit_date",
    "entry_price",
    "exit_price",
    "gross_return",
    "net_return",
    "holding_weeks",
]


def run_backtest(df, strategy, cfg=Config()):
    d = df.reset_index(drop=True)
    n = len(d)
    if n < 2:
        raise ValueError("Cần ít nhất hai tuần trong khoảng đánh giá.")
    if (d.close <= 0).any():
        raise ValueError(
            "Giá <= 0: mô hình tỷ suất phần trăm không hợp lệ. Chọn khoảng giá dương có giải trình hoặc dùng mô hình P&L hợp đồng riêng."
        )
    dates = d.price_date.to_numpy()
    p = d.close.to_numpy(float)
    f = cfg.cost_bps / 10000
    trades = []
    equity = np.ones(n)
    exposed = np.zeros(n, dtype=bool)
    if strategy == "M0":
        equity = (p / p[0]) * (1 - f)
        equity[-1] *= 1 - f
        exposed[1:] = True
        return pd.DataFrame({"price_date": dates, "equity": equity, "exposed": exposed}), pd.DataFrame(
            columns=TRADE_COLS
        )
    i = 0
    capital = 1.0
    while i < n:
        equity[i] = capital
        if not bool(d.at[i, strategy]) or i + 1 + cfg.hold >= n:
            i += 1
            continue
        entry = i + 1
        exit = entry + cfg.hold
        gross = p[exit] / p[entry] - 1
        net = (1 - f) * (1 + gross) * (1 - f) - 1
        equity[entry : exit + 1] = capital * (1 - f) * p[entry : exit + 1] / p[entry]
        equity[exit] *= 1 - f
        exposed[entry + 1 : exit + 1] = True
        trades.append(
            [strategy, dates[i], dates[entry], dates[exit], p[entry], p[exit], gross, net, cfg.hold]
        )
        capital = equity[exit]
        i = exit  # tín hiệu ở ngày thoát có thể tạo lệnh cho tuần sau
    return pd.DataFrame({"price_date": dates, "equity": equity, "exposed": exposed}), pd.DataFrame(
        trades, columns=TRADE_COLS
    )
