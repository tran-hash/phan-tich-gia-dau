"""Hợp đồng dữ liệu tuần; không tự suy đoán ngày công bố COT."""

import numpy as np
import pandas as pd

REQUIRED = ["price_date", "cot_date", "release_date", "close", "long", "short", "open_interest"]
ALIASES = {
    "noncommPositionsLongAll": "long",
    "noncommPositionsShortAll": "short",
    "openInterestAll": "open_interest",
}


def load_data(source):
    return validate_data(pd.read_csv(source))


def validate_data(frame):
    df = frame.copy().rename(columns={k: v for k, v in ALIASES.items() if v not in frame.columns})
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột: {sorted(missing)}")
    for c in ["price_date", "cot_date", "release_date"]:
        original = df[c]
        df[c] = pd.to_datetime(original, errors="coerce").dt.normalize()
        if (original.notna() & df[c].isna()).any():
            raise ValueError(f"Ngày không hợp lệ: {c}")
    if df.empty or df.price_date.isna().any() or df.price_date.duplicated().any():
        raise ValueError("Ngày giá trống hoặc trùng; cần một dòng mỗi tuần.")
    df = df.sort_values("price_date").reset_index(drop=True)
    if (
        not df.price_date.dt.dayofweek.eq(4).all()
        or not df.price_date.diff().dropna().eq(pd.Timedelta(days=7)).all()
    ):
        raise ValueError(
            "price_date phải là nhãn thứ Sáu liên tục, mỗi tuần một dòng. Không bỏ tuần tùy tiện."
        )
    for c in ["close", "long", "short", "open_interest", "brent_close"]:
        if c not in df:
            continue
        old = df[c]
        df[c] = pd.to_numeric(old, errors="coerce")
        if (old.notna() & df[c].isna()).any() or np.isinf(df[c]).any():
            raise ValueError(f"Số không hợp lệ: {c}")
    if df.close.isna().any():
        raise ValueError("Thiếu giá tuần; cần C xử lý và ghi rõ phương pháp.")
    cols = ["cot_date", "release_date", "long", "short", "open_interest"]
    present = df[cols].notna().all(axis=1)
    partial = df[cols].notna().any(axis=1) & ~present
    if partial.any():
        raise ValueError("COT thiếu một phần: cần đủ ngày/vị thế hoặc để trống cả 5 cột.")
    d = df.loc[present]
    if d.empty:
        raise ValueError("Không có báo cáo COT hợp lệ.")
    if (d.cot_date > d.release_date).any() or (d.release_date > d.price_date).any():
        raise ValueError("Vi phạm cot_date <= release_date <= price_date.")
    if d.cot_date.duplicated().any() or not d.cot_date.is_monotonic_increasing:
        raise ValueError("COT phải mới, không lặp báo cáo cũ, theo thứ tự thời gian.")
    if (
        (d.open_interest <= 0).any()
        or (d[["long", "short"]] < 0).any().any()
        or (d[["long", "short"]].gt(d.open_interest, axis=0)).any().any()
    ):
        raise ValueError("Vị thế/OI không hợp lệ.")
    if (d[["long", "short", "open_interest"]] % 1 != 0).any().any():
        raise ValueError("Số hợp đồng phải là số nguyên.")
    return df


def prepare_weekly(prices, cot, as_of=None):
    """Ghép giá ngày và COT độc lập. Nếu nhiều báo cáo cùng tuần, chỉ dùng bản mới nhất có sẵn; không forward-fill."""
    p = prices.copy()
    c = cot.copy().rename(columns={k: v for k, v in ALIASES.items() if v not in cot.columns})
    p = p.rename(columns={"date": "price_date", "Date": "price_date", "Close": "close"})
    for col in ["price_date"]:
        p[col] = pd.to_datetime(p[col], errors="raise").dt.normalize()
    p["close"] = pd.to_numeric(p.close, errors="raise")
    if p.price_date.duplicated().any() or p.close.isna().any():
        raise ValueError("Giá ngày trùng hoặc thiếu.")
    p = p.sort_values("price_date")
    p["week"] = p.price_date.dt.to_period("W-FRI").dt.end_time.dt.normalize()
    weekly = (
        p.groupby("week", as_index=False)
        .last()
        .rename(columns={"price_date": "actual_close_date", "week": "price_date"})
    )
    # Chỉ giữ các tuần có nhãn thứ Sáu <= mốc chốt dữ liệu.
    # Với thứ Sáu nghỉ lễ, có thể cung cấp as_of là ngày chốt đã xác nhận.
    cutoff = pd.Timestamp(as_of).normalize() if as_of is not None else p.price_date.max()
    if pd.isna(cutoff) or cutoff < p.price_date.max():
        raise ValueError("Ngày chốt phải không sớm hơn ngày giá cuối.")
    weekly = weekly.loc[weekly.price_date.le(cutoff)].reset_index(drop=True)
    weekly = weekly[
        ["price_date", "actual_close_date", "close"] + (["brent_close"] if "brent_close" in weekly else [])
    ]
    for col in ["cot_date", "release_date"]:
        c[col] = pd.to_datetime(c[col], errors="raise").dt.normalize()
    if (
        c[["cot_date", "release_date"]].isna().any().any()
        or c.cot_date.duplicated().any()
        or (c.cot_date > c.release_date).any()
    ):
        raise ValueError("Ngày báo cáo COT không hợp lệ.")
    c = c.sort_values(["release_date", "cot_date"])
    c["week"] = c.release_date.dt.to_period("W-FRI").dt.end_time.dt.normalize()
    c = c.groupby("week", as_index=False).last().rename(columns={"week": "price_date"})
    result = weekly.merge(c[REQUIRED[:3] + REQUIRED[4:]], on="price_date", how="left")
    return validate_data(result)
