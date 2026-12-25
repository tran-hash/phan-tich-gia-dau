"""
Kiểm định đơn giản xem lợi suất của chiến lược có đáng tin hay chỉ do may mắn.

Hai phép kiểm tra trên bảng giao dịch (mỗi dòng = một lệnh đã đóng):
  1. Bỏ lệnh lãi nhất: nếu lợi suất tổng biến mất thì kết quả phụ thuộc vào một lệnh.
  2. t-test một mẫu: lợi suất trung bình mỗi lệnh có khác 0 một cách đáng kể không? (p < 0,05 thì có)

Với ít hơn MIN_TRADES lệnh, t-test không đáng tin nên để trống.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src.model.analysis_summary import COT_STRATEGIES

MIN_TRADES = 5


def compound(returns):
    """Lợi suất tổng khi các lệnh nối tiếp nhau (lãi kép)."""
    return float(np.prod(1 + returns) - 1)


def trade_significance(trades):
    """Một dòng cho mỗi chiến lược COT: lợi suất tổng, khi bỏ lệnh tốt nhất, và t-test."""
    rows = []
    for strategy in COT_STRATEGIES:
        returns = trades.loc[trades.strategy == strategy, "net_return"].reset_index(drop=True)
        row = {"strategy": strategy, "trades": len(returns)}
        if returns.empty:
            rows.append(row | {"note": "Không có giao dịch"})
            continue
        without_best = returns.drop(returns.idxmax())
        row |= {
            "cumulative_return": compound(returns),
            "return_without_best_trade": compound(without_best),
            "best_trade": returns.max(),
        }
        if len(returns) >= MIN_TRADES:
            t_stat, p_value = stats.ttest_1samp(returns, 0.0)
            row |= {"mean_return": returns.mean(), "t_stat": t_stat, "p_value": p_value}
            row["note"] = "Có ý nghĩa thống kê (p < 0,05)" if p_value < 0.05 else "Chưa có ý nghĩa thống kê"
        else:
            row["note"] = f"Quá ít lệnh (< {MIN_TRADES}), chưa thể kết luận"
        rows.append(row)
    columns = [
        "strategy",
        "trades",
        "cumulative_return",
        "return_without_best_trade",
        "best_trade",
        "mean_return",
        "t_stat",
        "p_value",
        "note",
    ]
    return pd.DataFrame(rows).reindex(columns=columns)
