"""
Lay COT (WTI) MIEN PHI tu CFTC va tao data/raw/cot_raw.csv
Cai dat:  pip install cot_reports
Chay:     python -m src.data.fetch_cot        (can co mang, tai khoang 17 file nam 2010 -> nay)
"""

import pandas as pd
import cot_reports as cot

from config import DATA_RAW

YEARS = range(2010, pd.Timestamp.today().year + 1)
WTI_CODE = "067651"  # ma hop dong WTI (NYMEX) trong bao cao Legacy cua CFTC

frames = []
for y in YEARS:
    try:
        frames.append(cot.cot_year(year=y, cot_report_type="legacy_fut", store_txt=False, verbose=False))
        print("OK", y)
    except Exception as e:
        print("Bo qua nam", y, "->", e)
if not frames:
    raise SystemExit("Khong tai duoc nam nao. Kiem tra ket noi mang.")
raw = pd.concat(frames, ignore_index=True)


def find(*keys):
    """Tim ten cot chua tat ca tu khoa (khong phan biet hoa thuong)."""
    for c in raw.columns:
        if all(k.lower() in c.lower() for k in keys):
            return c
    raise SystemExit(f"Khong thay cot {keys}. Cac cot hien co: {list(raw.columns)[:12]}")


c_code = find("contract market code")
c_name = find("market and exchange")
c_date = find("as of date", "yyyy-mm-dd")
c_oi = find("open interest (all)")
c_long = find("noncommercial positions-long (all)")
c_short = find("noncommercial positions-short (all)")

mask = raw[c_code].astype(str).str.strip().str.lstrip("0") == WTI_CODE.lstrip("0")
wti = raw[mask]
if wti.empty:  # du phong neu ma doi: loc theo ten
    wti = raw[
        raw[c_name].str.contains("WTI-PHYSICAL|CRUDE OIL, LIGHT SWEET", case=False, na=False)
        & raw[c_name].str.contains("NEW YORK MERCANTILE", case=False, na=False)
    ]
if wti.empty:
    raise SystemExit("Khong loc duoc hop dong WTI.")
print("Hop dong tim thay:", wti[c_name].unique())

out = (
    pd.DataFrame(
        {
            "date": pd.to_datetime(wti[c_date]),
            "openInterestAll": pd.to_numeric(wti[c_oi], errors="coerce"),
            "noncommPositionsLongAll": pd.to_numeric(wti[c_long], errors="coerce"),
            "noncommPositionsShortAll": pd.to_numeric(wti[c_short], errors="coerce"),
        }
    )
    .dropna()
    .drop_duplicates("date")
    .sort_values("date")
)

DATA_RAW.mkdir(parents=True, exist_ok=True)
out.to_csv(DATA_RAW / "cot_raw.csv", index=False)
print(f"Da luu data/raw/cot_raw.csv: {len(out)} tuan, {out.date.min().date()} -> {out.date.max().date()}")
