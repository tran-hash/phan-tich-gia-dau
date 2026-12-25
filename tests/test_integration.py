"""Kiểm tra tích hợp toàn pipeline (dữ liệu -> đặc trưng -> backtest -> kết quả đã xuất). Cần chạy run_all.py trước."""

import numpy as np
import pandas as pd
from config import DATA, OUTPUT_EDA, OUTPUT_MODEL, Config
from src.data.data_loader import load_data, prepare_weekly, validate_data
from src.model.pipeline import build_model, evaluate
from src.model.sensitivity import sensitivity_analysis


def main():
    d = load_data(DATA / "weekly_dataset.csv")
    p = DATA
    assert len(d) == 885 and d.cot_date.notna().sum() == 827
    assert d.price_date.max() == pd.Timestamp("2026-12-18")
    assert d.loc[d.price_date.between("2025-10-03", "2025-11-14"), "cot_date"].isna().all()
    assert d.close.gt(0).all() and not d.price_date.duplicated().any()
    print("PASS 1: Dữ liệu tuần + tuần thiếu COT trong đợt gián đoạn")
    reconstructed = prepare_weekly(pd.read_csv(p / "price_daily_clean.csv"), pd.read_csv(p / "cot_clean.csv"))
    cols = [
        "price_date",
        "cot_date",
        "release_date",
        "close",
        "long",
        "short",
        "open_interest",
        "brent_close",
    ]
    pd.testing.assert_frame_equal(reconstructed[cols], d[cols], check_dtype=False)
    print("PASS 2: Adapter tái lập đúng dữ liệu giá/COT, không giữ tuần cuối chưa hoàn thành")
    original = pd.read_csv(OUTPUT_EDA / "bang_dac_trung_tuan.csv")
    m = build_model(d)
    for a, b in [
        ("net_position", "net_position"),
        ("net_position_ratio", "net_position_ratio"),
        ("npr_change", "npr_change"),
        ("position_percentile", "position_percentile"),
        ("ma", "ma"),
        ("weekly_return", "weekly_return"),
    ]:
        np.testing.assert_allclose(m[a], original[b], equal_nan=True)
    print("PASS 3: Đặc trưng của EDA và của mô hình khớp nhau")
    cols = ["net_position_ratio", "npr_change", "position_percentile", "ma", "regime", "M4"]
    pd.testing.assert_frame_equal(m.loc[:299, cols], build_model(d.iloc[:300])[cols])
    assert (m.loc[d.cot_date.isna(), "regime"] == "unavailable").all()
    print("PASS 4: Đặc trưng không thay đổi khi cắt bỏ tương lai; tuần thiếu COT không có tín hiệu")
    cfg = Config()
    for lo, hi in [
        (None, "2020-12-31"),
        ("2021-01-01", "2022-12-31"),
        ("2023-01-01", "2025-12-31"),
        ("2026-01-01", "2026-12-11"),
    ]:
        result = evaluate(m, cfg, lo, hi)
        assert len(result["metrics"]) == 5
        assert result["curves"].groupby("strategy").size().nunique() == 1
        assert result["period"].forward_return_8w.tail(8).isna().all()
        for strategy, trades in result["trades"].groupby("strategy"):
            trades = trades.sort_values("entry_date")
            assert (trades.entry_date - trades.signal_date).dt.days.eq(7).all()
            assert (trades.exit_date - trades.entry_date).dt.days.eq(7 * cfg.hold).all()
            assert (trades.entry_date.iloc[1:].to_numpy() > trades.exit_date.iloc[:-1].to_numpy()).all()
            assert trades.exit_date.max() <= pd.Timestamp(hi)
            capital = result["curves"].query("strategy==@strategy").equity.iloc[-1]
            np.testing.assert_allclose(capital, (1 + trades.net_return).prod())
    print("PASS 5: Bốn giai đoạn, năm chiến lược; độ trễ, phí lãi kép, không chồng lấn, không vượt kỳ")
    for name, lo, hi, expected_active in [
        ("development", None, "2020-12-31", 48),
        ("validation", "2021-01-01", "2022-12-31", 24),
    ]:
        s = sensitivity_analysis(d, cfg, lo, hi)
        assert len(s) == 48 and s.groupby("strategy").size().eq(12).all()
        assert s.trades.gt(0).sum() == expected_active
        assert s.period_end.max() <= pd.Timestamp(hi)
        csv = pd.read_csv(
            OUTPUT_MODEL / "results" / f"{name}_sensitivity.csv", parse_dates=["period_start", "period_end"]
        )
        pd.testing.assert_frame_equal(s, csv, check_dtype=False)
    print("PASS 6: 96 lượt độ nhạy (48 phát triển / 48 xác thực); khớp CSV")
    bad = d.copy()
    i = bad.cot_date.first_valid_index()
    bad.loc[i, "release_date"] = bad.loc[i, "price_date"] + pd.Timedelta(days=1)
    try:
        validate_data(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("Không bắt được ngày công bố tương lai")
    print("PASS 7: Phát hiện COT có ngày công bố sau tuần ghép")
    reference = pd.read_csv(OUTPUT_MODEL / "results" / "test_metrics.csv")
    actual = evaluate(m, cfg, "2023-01-01", "2025-12-31")["metrics"]
    pd.testing.assert_frame_equal(actual, reference, check_dtype=False)
    print("PASS 8: Kết quả kiểm định khớp bảng đã xuất")


def test_integration():
    main()


if __name__ == "__main__":
    main()
