"""So sánh 12 cấu hình cho từng chiến lược COT M1–M4 trên cùng một kỳ."""

from dataclasses import replace
from itertools import product

import pandas as pd

from src.model.analysis_summary import COT_STRATEGIES, strategy_diagnostics
from src.model.pipeline import build_model, evaluate


def sensitivity_analysis(df, cfg, start, end):
    rows = []
    # Mỗi tổ hợp chỉ tạo mô hình và backtest một lần, sau đó lấy đủ M1–M4.
    for w, q, h in product([52, 104], [0.80, 0.85], [2, 4, 8]):
        c = replace(cfg, window=w, threshold=q, hold=h)
        result = evaluate(build_model(df, c), c, start, end, common_warmup=max(104, cfg.window, cfg.ma))
        metrics = result["metrics"].set_index("strategy")
        diagnostics = strategy_diagnostics(result, c).set_index("strategy")
        for strategy in COT_STRATEGIES:
            row = metrics.loc[strategy].to_dict()
            info = diagnostics.loc[strategy]
            rows.append(
                {
                    "strategy": strategy,
                    "window": w,
                    "threshold": q,
                    "hold": h,
                    "ma": c.ma,
                    **row,
                    "signals": int(info.signals),
                    "status": info.status,
                    "reason": info.reason,
                    "period_start": result["period"].price_date.iloc[0],
                    "period_end": result["period"].price_date.iloc[-1],
                }
            )
    return pd.DataFrame(rows)
