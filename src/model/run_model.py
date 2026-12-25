"""
BƯỚC 4 - Mô hình chế độ vị thế COT, backtest, độ nhạy và kiểm định. Đầu vào: data/processed/weekly_dataset.csv.

Chạy:  python -m src.model.run_model        (hoặc python run_all.py để chạy cả pipeline)
Đầu ra: outputs/model/results/*.csv, outputs/model/figures/*.png, outputs/model/run_metadata.json
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from config import DATA, OUTPUT_MODEL, Config
from src.data.data_loader import load_data
from src.eda.weekly_stats import descriptive
from src.model.pipeline import build_model, evaluate
from src.model.sensitivity import sensitivity_analysis
from src.model.significance import trade_significance
from src.model.visualization import export_figures

WARNING = "USER-SUPPLIED DATA - COT release dates partly estimated; simulated returns"
LATEST_START = "2026-01-01"  # giai đoạn sau kỳ test: ngắn, chỉ để tham khảo, không tối ưu tham số


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DATA / "weekly_dataset.csv", help="CSV dữ liệu tuần")
    parser.add_argument("--cost-bps", type=float, default=10, help="phí mỗi chiều (bps)")
    parser.add_argument("--development-end", default="2020-12-31")
    parser.add_argument("--validation-end", default="2022-12-31")
    parser.add_argument("--test-end", default="2025-12-31")
    return parser.parse_args()


def make_periods(args, last_week):
    dev, val, test = (pd.Timestamp(x) for x in (args.development_end, args.validation_end, args.test_end))
    if not dev < val < test:
        raise ValueError("Mốc thời gian phải tăng dần.")
    day = pd.Timedelta(days=1)
    periods = {
        "development": (None, dev),
        "validation": (dev + day, val),
        "test": (val + day, test),
        "full": (None, last_week),
    }
    if last_week > test:
        periods["latest_2026"] = (LATEST_START, last_week)
    return periods


def main():
    args = parse_args()
    cfg = Config(cost_bps=args.cost_bps)
    df = load_data(args.file)
    results_dir = OUTPUT_MODEL / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(df, cfg)
    model.to_csv(results_dir / "model_features.csv", index=False)
    for key, table in descriptive(model).items():
        table.to_csv(results_dir / f"eda_{key}.csv", index=key == "summary")

    periods = make_periods(args, df.price_date.max())
    results = {}
    for name, (start, end) in periods.items():
        result = evaluate(model, cfg, start, end)
        results[name] = result
        for key in ("metrics", "curves", "trades", "regimes"):
            result[key].to_csv(results_dir / f"{name}_{key}.csv", index=False)
        trade_significance(result["trades"]).to_csv(results_dir / f"{name}_significance.csv", index=False)

    # Độ nhạy chỉ chạy trên kỳ phát triển và xác thực, không bao giờ trên test.
    for split in ("development", "validation"):
        sensitivity_analysis(df, cfg, *periods[split]).to_csv(
            results_dir / f"{split}_sensitivity.csv", index=False
        )

    export_figures(model, results["test"], OUTPUT_MODEL / "figures", WARNING + " | fixed-parameter test")
    metadata = {
        "input_file": args.file.name,
        "observations": len(df),
        "parameters": asdict(cfg),
        "periods": {k: [str(x) for x in v] for k, v in periods.items()},
        "warning": WARNING,
        "selection": "fixed reference configuration; sensitivity on development/validation only, never test",
    }
    (OUTPUT_MODEL / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(WARNING)
    print(results["test"]["metrics"].to_string(index=False))
    print(trade_significance(results["test"]["trades"]).round(3).to_string(index=False))
    print(f"Đã xuất kết quả: {OUTPUT_MODEL}")


if __name__ == "__main__":
    main()
