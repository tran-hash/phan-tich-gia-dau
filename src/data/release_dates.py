"""
Ngày CÔNG BỐ của báo cáo COT (release_date).

COT ghi nhận vị thế vào thứ Ba nhưng CFTC công bố sau đó, nên một tín hiệu chỉ được dùng từ
ngày công bố. Dùng sai ngày sẽ gây look-ahead bias (dùng thông tin chưa có ở thời điểm giao dịch).

Thứ tự ưu tiên khi xác định ngày công bố:
  1. Thông báo ngoại lệ của CFTC (data/reference/cftc_release_overrides.csv), cột `basis`:
       official = CFTC nêu đúng ngày
       bounded  = CFTC chỉ nêu tuần  -> lấy thứ Sáu của tuần đó (chặn trên, an toàn)
       modeled  = CFTC chỉ nêu nhịp công bố -> mô phỏng hàng đợi, luôn nghiêng về phía muộn
  2. Quy tắc thường (basis = "estimated"): thứ Sáu cùng tuần; hoãn tới thứ Hai nếu thứ Năm/thứ Sáu
     là ngày nghỉ liên bang. Từ 14/12/2026 CFTC công bố 2 lần/tuần (thứ Hai -> thứ Tư, thứ Tư -> thứ Sáu).
"""

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from config import DATA_REFERENCE

OVERRIDES_PATH = DATA_REFERENCE / "cftc_release_overrides.csv"
SEMIWEEKLY_FIRST_ASOF = pd.Timestamp("2026-12-14")
HOLIDAYS = set(USFederalHolidayCalendar().holidays("2008-01-01", "2032-12-31"))
ONE_DAY = pd.Timedelta(days=1)


def load_overrides(path=OVERRIDES_PATH):
    """Trả về {ngày ghi nhận 'YYYY-MM-DD': (ngày công bố, basis)}; không có file thì trả dict rỗng."""
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return {
        pd.Timestamp(r.cot_date).strftime("%Y-%m-%d"): (pd.Timestamp(r.release_date), r.basis)
        for r in table.itertuples()
    }


OVERRIDES = load_overrides()


def estimate_release_date(cot_date, use_overrides=True):
    """Trả về (release_date, basis) cho một ngày ghi nhận COT."""
    day = pd.Timestamp(cot_date).normalize()
    key = day.strftime("%Y-%m-%d")
    if use_overrides and key in OVERRIDES:
        return OVERRIDES[key]

    if day >= SEMIWEEKLY_FIRST_ASOF:
        release = day + pd.Timedelta(days=2)
    else:
        release = day + pd.Timedelta(days=(4 - day.weekday()) % 7)  # thứ Sáu cùng tuần

    friday_delayed = release in HOLIDAYS or (release - ONE_DAY) in HOLIDAYS
    if release.weekday() == 4 and friday_delayed:
        release += pd.Timedelta(days=3)  # hoãn tới thứ Hai
    return release, "estimated"


def build_cot_clean(cot_raw):
    """cot_raw: date, openInterestAll, noncommPositionsLongAll, noncommPositionsShortAll."""
    cot = cot_raw.rename(
        columns={
            "date": "cot_date",
            "openInterestAll": "open_interest",
            "noncommPositionsLongAll": "long",
            "noncommPositionsShortAll": "short",
        }
    )
    cot["cot_date"] = pd.to_datetime(cot["cot_date"]).dt.normalize()
    cot = cot.sort_values("cot_date").drop_duplicates("cot_date").reset_index(drop=True)

    released = cot["cot_date"].map(estimate_release_date)
    cot["release_date"] = [date for date, _ in released]
    cot["release_basis"] = [basis for _, basis in released]
    for col in ("long", "short", "open_interest"):
        cot[col] = pd.to_numeric(cot[col], errors="raise").astype("int64")
    return cot[["cot_date", "release_date", "long", "short", "open_interest", "release_basis"]]
