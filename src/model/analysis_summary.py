"""Chẩn đoán và diễn giải kết quả lịch sử; không thay đổi mô hình hay dữ liệu."""

import pandas as pd

from config import Config, LABELS

COT_STRATEGIES = tuple(s for s in LABELS if s != "M0")
NOT_DEFINED = "Không xác định"
NOT_APPLICABLE = "Không áp dụng"


def percent(value):
    return NOT_DEFINED if pd.isna(value) else f"{value:.2%}"


def no_signal_reason(period, strategy, cfg=Config()):
    """Nêu điều kiện không đạt khi tín hiệu bằng 0, theo dữ liệu kỳ đang xem."""
    rank = period.position_percentile.dropna()
    if rank.empty:
        return "Chưa có phân vị NPR hợp lệ trong kỳ."
    if strategy in ("M1", "M4"):
        if rank.max() <= cfg.threshold:
            return f"Phân vị NPR cao nhất {rank.max():.2%}, chưa vượt ngưỡng " f"{cfg.threshold:.0%}."
        if not period["M1"].any():
            return "Không có tuần đồng thời phân vị NPR vượt ngưỡng trên và ΔNPR giảm."
        if strategy == "M4":
            return f"Có Bullish Unwind nhưng không có tuần đồng thời giá vượt MA{cfg.ma}."
    elif strategy == "M2":
        if rank.min() >= 1 - cfg.threshold:
            return f"Phân vị NPR thấp nhất {rank.min():.2%}, chưa dưới ngưỡng " f"{1-cfg.threshold:.0%}."
        return "Không có tuần đồng thời phân vị NPR dưới ngưỡng dưới và ΔNPR tăng."
    elif strategy == "M3":
        return "Không xuất hiện Bullish Unwind hoặc Bearish Unwind."
    return "Không có tuần thỏa quy tắc tín hiệu."


def strategy_diagnostics(result, cfg=Config()):
    metrics = result["metrics"].set_index("strategy")
    period = result["period"]
    rows = []
    for strategy in COT_STRATEGIES:
        signals = int(period[strategy].sum())
        row = metrics.loc[strategy]
        orders = int(row.trades)
        if orders == 0:
            status = "Không phát sinh giao dịch"
            reason = (
                no_signal_reason(period, strategy, cfg)
                if signals == 0
                else "Có tín hiệu nhưng không đủ thời gian vào và thoát lệnh trọn vẹn trong kỳ."
            )
        else:
            status = "Có giao dịch"
            reason = (
                f"{orders} lệnh hoàn tất từ {signals} tín hiệu; lợi suất ròng "
                f"{percent(row.cumulative_return)}, tỷ lệ thắng {percent(row.win_rate)}."
            )
            if orders < 5:
                reason += " Số lệnh ít; chưa đủ cơ sở đánh giá ổn định."
        rows.append(
            {"strategy": strategy, "signals": signals, "trades": orders, "status": status, "reason": reason}
        )
    return pd.DataFrame(rows)


def backtest_commentary(result, cfg=Config()):
    metrics = result["metrics"].set_index("strategy")
    diagnostic = strategy_diagnostics(result, cfg)
    active = diagnostic.loc[diagnostic.trades.gt(0), "strategy"].tolist()
    lines = [
        f"M0 (đối chứng mua và giữ) có lợi suất tích lũy {percent(metrics.loc['M0', 'cumulative_return'])}."
    ]
    if active:
        observed = metrics.loc[active, "cumulative_return"]
        best_value = observed.max()
        best = ", ".join(observed.index[observed.eq(best_value)])
        more = int((observed > metrics.loc["M0", "cumulative_return"]).sum())
        lines.append(
            f"Trong {len(active)}/4 chiến lược COT có lệnh, {best} có lợi suất quan sát cao nhất ({percent(best_value)}); {more}/{len(active)} chiến lược có lợi suất cao hơn M0. Đây chỉ là so sánh trong kỳ."
        )
    else:
        lines.append(
            "Không có chiến lược COT nào hoàn tất giao dịch trong kỳ; không thể so sánh hiệu quả giao dịch theo lệnh."
        )
    for row in diagnostic.itertuples(index=False):
        if row.trades == 0:
            lines.append(f"{row.strategy}: Không phát sinh giao dịch. {row.reason}")
    if "M1" in active and "M4" in active:
        delta = (metrics.loc["M4", "cumulative_return"] - metrics.loc["M1", "cumulative_return"]) * 100
        lines.append(
            f"Chênh lệch lợi suất M4 − M1: {delta:+.2f} điểm phần trăm; không tự suy ra tác động nhân quả của MA."
        )
    if active and (diagnostic.loc[diagnostic.trades.gt(0), "trades"] < 5).any():
        lines.append(
            "Một số chiến lược chỉ có dưới 5 lệnh hoàn tất; cần thận trọng với tỷ lệ thắng và Sharpe."
        )
    lines.append(
        "Không dùng kết quả kỳ kiểm định để chọn lại tham số; vốn không biến động ở chiến lược không vào lệnh không chứng minh hiệu quả."
    )
    return lines


def sensitivity_summary(rows):
    if rows.empty:
        raise ValueError("Không có kết quả độ nhạy.")
    active = rows.loc[rows.trades.gt(0)]
    return {
        "n": len(rows),
        "active": len(active),
        "no_trade": int(rows.trades.eq(0).sum()),
        "positive": int(active.cumulative_return.gt(0).sum()),
        "min_return": active.cumulative_return.min(),
        "max_return": active.cumulative_return.max(),
        "min_trades": int(active.trades.min()) if len(active) else None,
        "max_trades": int(active.trades.max()) if len(active) else None,
        "sharpe_defined": int(rows.sharpe.notna().sum()),
    }
