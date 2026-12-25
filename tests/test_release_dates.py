"""Kiểm thử ngày công bố COT, ghép giá-COT theo tuần công bố và kiểm định đơn giản."""

import numpy as np
import pandas as pd
import pytest

from src.data.data_loader import prepare_weekly, validate_data
from src.data.release_dates import OVERRIDES, build_cot_clean, estimate_release_date
from src.model.significance import trade_significance

T = pd.Timestamp


@pytest.mark.parametrize(
    "as_of, expected",
    [
        # Lịch chính thức của CFTC năm 2027 (2 lần/tuần): thứ Hai -> thứ Tư; thứ Tư -> thứ Sáu; lễ -> thứ Hai
        ("2027-01-18", "2027-01-20"),
        ("2027-01-27", "2027-01-29"),
        ("2027-11-10", "2027-11-15"),
        ("2027-11-24", "2027-11-29"),
        ("2027-12-22", "2027-12-27"),
        ("2027-06-16", "2027-06-21"),
        # Lịch cũ: ghi nhận thứ Ba -> công bố thứ Sáu; tuần lễ Tạ ơn hoãn tới thứ Hai
        ("2026-11-17", "2026-11-20"),
        ("2026-11-24", "2026-11-30"),
        ("2018-12-04", "2018-12-07"),
    ],
)
def test_regular_rules(as_of, expected):
    assert estimate_release_date(as_of)[0] == T(expected)


@pytest.mark.parametrize(
    "as_of, expected, basis",
    [
        ("2026-12-14", "2026-12-16", "official"),  # lịch mới 2 lần/tuần
        ("2025-09-30", "2025-11-19", "official"),  # shutdown 2025: lịch gốc 03/10
        ("2025-10-28", "2025-12-05", "official"),  # lịch gốc 31/10
        ("2025-11-04", "2025-12-09", "official"),  # lịch gốc 07/11
        ("2025-01-07", "2025-01-13", "official"),  # quốc tang Carter
        ("2023-02-07", "2023-03-03", "official"),  # sự cố ION
        ("2018-12-24", "2019-02-01", "official"),  # shutdown 2018-19
        ("2013-10-01", "2013-10-25", "official"),  # shutdown 2013
        ("2013-10-08", "2013-11-01", "bounded"),
        ("2018-12-31", "2019-02-05", "modeled"),
    ],
)
def test_cftc_special_announcements(as_of, expected, basis):
    assert estimate_release_date(as_of) == (T(expected), basis)


def test_overrides_are_never_earlier_than_regular_rule():
    """Thông báo ngoại lệ chỉ làm công bố MUỘN hơn quy tắc thường, không bao giờ sớm hơn."""
    for as_of, (release, _) in OVERRIDES.items():
        if as_of < "2026-12-14":
            assert release >= estimate_release_date(as_of, use_overrides=False)[0], as_of


def _daily(end, start="2025-10-06"):
    return pd.DataFrame({"price_date": pd.bdate_range(start, end), "close": 60.0, "brent_close": 64.0})


def _cot(dates):
    return pd.DataFrame(
        {
            "date": dates,
            "openInterestAll": [100] * len(dates),
            "noncommPositionsLongAll": range(30, 30 + len(dates)),
            "noncommPositionsShortAll": [10] * len(dates),
        }
    )


def test_cot_is_not_used_before_it_was_published():
    """Báo cáo ghi nhận 28/10/2025 chỉ có từ 05/12/2025 -> hai tuần 31/10 và 07/11 phải trống COT."""
    weekly = prepare_weekly(
        _daily("2025-12-12"), build_cot_clean(_cot(["2025-10-21", "2025-10-28", "2025-11-04"]))
    )
    row = weekly.set_index("price_date")
    for friday in ("2025-10-31", "2025-11-07"):
        assert pd.isna(row.loc[friday, "cot_date"])
    assert row.loc["2025-12-05", "cot_date"] == T("2025-10-28")


def test_unfinished_last_week_is_dropped():
    cot = build_cot_clean(_cot(["2026-02-17"]))
    weekly = prepare_weekly(_daily("2026-03-04", "2026-02-02"), cot)  # thứ Tư: tuần 02-06/03 chưa xong
    assert weekly.price_date.max() == T("2026-02-27")


def test_future_release_is_rejected():
    cot = build_cot_clean(_cot(["2026-02-17"]))
    weekly = prepare_weekly(_daily("2026-03-06", "2026-02-02"), cot)
    weekly.loc[weekly.cot_date.notna(), "release_date"] += pd.Timedelta(days=30)
    with pytest.raises(ValueError):
        validate_data(weekly)


def _trades(returns, strategy="M2"):
    return pd.DataFrame({"strategy": strategy, "net_return": returns})


def test_significance_detects_single_lucky_trade():
    result = (
        trade_significance(_trades([0.25, -0.02, -0.03, 0.01, -0.02, 0.0])).set_index("strategy").loc["M2"]
    )
    assert result.cumulative_return > 0.15 > result.return_without_best_trade
    assert result.p_value > 0.05


def test_significance_skips_ttest_with_few_trades():
    result = trade_significance(_trades([0.10, 0.05])).set_index("strategy").loc["M2"]
    assert np.isnan(result.p_value) and "Quá ít lệnh" in result.note
