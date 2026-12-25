"""
BƯỚC 2 - Ghép giá và COT thành bảng tuần chuẩn cho mô hình (đầu ra trong data/processed/).

Chạy:  python -m src.data.build_dataset      (cần crude_oil_clean_daily.csv và data/raw/cot_raw.csv)

Đầu ra:
  price_daily_clean.csv   giá ngày WTI/Brent (giữ giá âm 20/04/2020, có cờ wti_price_valid)
  cot_clean.csv           COT đã làm sạch + release_date + release_basis
  weekly_dataset.csv      bảng tuần đã ghép theo tuần CÔNG BỐ (đầu vào của mô hình và dashboard)
  weekly_extended.csv     cột phụ: tuổi thông tin, số báo cáo công bố/bị gộp trong tuần
  release_audit.csv       đối chiếu từng báo cáo: ngày công bố theo quy tắc cũ và theo thông báo CFTC
"""

import sys

import pandas as pd

from config import DATA, DATA_RAW
from src.data.data_loader import prepare_weekly, validate_data
from src.data.release_dates import build_cot_clean, estimate_release_date

WEEKLY_COLS = [
    "price_date",
    "cot_date",
    "release_date",
    "close",
    "long",
    "short",
    "open_interest",
    "brent_close",
    "data_source",
]
DAILY_FILE = DATA / "crude_oil_clean_daily.csv"
COT_FILE = DATA_RAW / "cot_raw.csv"


def release_week(dates):
    """Nhãn tuần (thứ Sáu) chứa ngày công bố."""
    return pd.to_datetime(dates).dt.to_period("W-FRI").dt.end_time.dt.normalize()


def make_price_daily(daily):
    """Giữ nguyên giá gốc (kể cả giá âm) để có bằng chứng; thêm cờ hợp lệ."""
    return pd.DataFrame(
        {
            "price_date": daily.index.strftime("%Y-%m-%d"),
            "close": daily["WTI_Price"].round(4).values,
            "brent_close": daily["Brent_Price"].round(4).values,
            "wti_price_valid": (daily["WTI_Price"] > 0).values,
        }
    )


def make_weekly_extended(weekly, cot):
    """Thông tin phụ cho từng tuần: báo cáo nào được dùng, cũ bao nhiêu ngày."""
    released = cot.groupby(release_week(cot.release_date)).size()
    extra = weekly[["price_date", "cot_date", "release_date"]].copy()
    extra["exec_date"] = extra.price_date + pd.Timedelta(days=7)  # tuần thực thi tín hiệu
    extra["release_basis"] = extra.cot_date.map(cot.set_index("cot_date").release_basis)
    extra["info_age_days"] = (extra.price_date - extra.cot_date).dt.days  # COT cũ bao nhiêu ngày
    extra["reports_released"] = extra.price_date.map(released).fillna(0).astype(int)
    extra["reports_dropped"] = (extra.reports_released - 1).clip(lower=0)  # chỉ giữ báo cáo mới nhất
    extra["is_catchup"] = (extra.release_date - extra.cot_date).dt.days > 7
    return extra


def make_release_audit(cot):
    """Mỗi báo cáo: ngày công bố theo quy tắc thường (cũ) so với thông báo CFTC (mới)."""
    audit = cot[["cot_date", "release_date", "release_basis"]].copy()
    audit["release_rule_old"] = cot.cot_date.map(lambda d: estimate_release_date(d, use_overrides=False)[0])
    audit["shift_days"] = (audit.release_date - audit.release_rule_old).dt.days
    audit["week_old"] = release_week(audit.release_rule_old)
    audit["week_new"] = release_week(audit.release_date)
    newest = audit.sort_values(["release_date", "cot_date"]).drop_duplicates("week_new", keep="last").index
    audit["kept_in_weekly"] = audit.index.isin(newest)
    return audit


def main():
    for path in (DAILY_FILE, COT_FILE):
        if not path.exists():
            sys.exit(f"Thiếu {path}. Chạy: python run_all.py --refresh")

    daily = pd.read_csv(DAILY_FILE, index_col="Date", parse_dates=True)
    price_daily = make_price_daily(daily)
    price_daily.to_csv(DATA / "price_daily_clean.csv", index=False)
    print(
        f"price_daily_clean.csv: {len(price_daily)} phiên, "
        f"{int((~price_daily.wti_price_valid).sum())} phiên giá WTI <= 0 (giữ nguyên, có cờ)"
    )

    cot = build_cot_clean(pd.read_csv(COT_FILE))
    cot.assign(
        cot_date=cot.cot_date.dt.strftime("%Y-%m-%d"), release_date=cot.release_date.dt.strftime("%Y-%m-%d")
    ).to_csv(DATA / "cot_clean.csv", index=False)
    print(
        f"cot_clean.csv: {len(cot)} báo cáo; nguồn ngày công bố: {cot.release_basis.value_counts().to_dict()}"
    )

    # prepare_weekly ghép theo tuần công bố, bỏ tuần cuối chưa kết thúc, rồi validate_data kiểm tra hợp đồng
    weekly = prepare_weekly(price_daily[["price_date", "close", "brent_close"]], cot)
    weekly["data_source"] = "yahoo_cftc_legacy"
    validate_data(weekly)

    audit = make_release_audit(cot)
    extra = make_weekly_extended(weekly, cot)

    def iso(frame):
        out = frame.copy()
        for col in out.select_dtypes("datetime").columns:
            out[col] = out[col].dt.strftime("%Y-%m-%d")
        return out

    iso(weekly[WEEKLY_COLS]).to_csv(DATA / "weekly_dataset.csv", index=False)  # ô trống = tuần không có COT
    iso(extra).to_csv(DATA / "weekly_extended.csv", index=False)
    iso(audit).to_csv(DATA / "release_audit.csv", index=False)

    n_cot = int(weekly.cot_date.notna().sum())
    print(
        f"weekly_dataset.csv: {len(weekly)} tuần ({weekly.price_date.iloc[0]:%Y-%m-%d} -> "
        f"{weekly.price_date.iloc[-1]:%Y-%m-%d}), {n_cot} tuần có COT, {len(weekly) - n_cot} tuần trống COT"
    )
    print(
        f"  - {int((audit.shift_days != 0).sum())} báo cáo có ngày công bố khác quy tắc cũ "
        f"(muộn hơn tối đa {int(audit.shift_days.max())} ngày) -> release_audit.csv"
    )
    print(
        f"  - {int((~audit.kept_in_weekly).sum())} báo cáo cùng tuần công bố bị gộp "
        "(vẫn còn đủ trong cot_clean.csv)"
    )
    print("  - Kiểm tra hợp đồng dữ liệu: ĐẠT")


if __name__ == "__main__":
    main()
