# ==============================================================================
# PHẦN III (NỬA ĐẦU): DATA ENGINEERING & EDA - PHÂN TÍCH GIÁ DẦU THÔ (WTI & BRENT)
# File: src/eda/price_eda.py   |   Chạy: python -m src.eda.price_eda [--refresh: tải lại giá từ Yahoo]
# Cài đặt: pip install yfinance pandas numpy matplotlib seaborn
#
# Phiên bản đã sửa (so với bản đầu):
#   [Sửa 1] Loại giá <= 0 (WTI 20/04/2020) khỏi mọi phép tính return, cực trị, MA, volatility
#   [Sửa 2] Xác suất tăng/giảm theo THÁNG tính trên chuỗi liên tục (không còn tháng 1 = 0%)
#   [Sửa 3] Mùa vụ theo TUẦN dùng chỉ số quy về 100 đầu năm (loại ảnh hưởng mức giá)
#   [Bổ sung] Pivot theo tuần cho cả WTI và Brent, lưu mọi bảng ra CSV, bỏ plt.show(),
#             bỏ tuần/tháng chưa kết thúc, in "số liệu điền báo cáo" ra file txt
# ==============================================================================
import os
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # chỉ lưu ảnh, không mở cửa sổ chặn chương trình
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATA, DATA_RAW, OUTPUT_EDA

plt.rcParams["figure.figsize"] = (14, 6)
plt.style.use("ggplot")
sns.set_palette("deep")

OUT = OUTPUT_EDA  # mọi bảng + ảnh nằm trong thư mục này
os.makedirs(OUT, exist_ok=True)
notes = []  # gom các con số để điền vào báo cáo


def note(text):
    print(text)
    notes.append(text)


# ------------------------------------------------------------------------------
# BƯỚC 1 & 2: THU THẬP DỮ LIỆU (2010 - 2026)
# ------------------------------------------------------------------------------
print("=== [1/5] ĐỌC DỮ LIỆU GIÁ ===")
cache = DATA_RAW / "price_cache.csv"


def download_prices():
    """Tải giá đóng cửa WTI (CL=F) và Brent (BZ=F) từ Yahoo Finance, lưu vào cache để tái lập kết quả."""
    import yfinance as yf

    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    closes = []
    for ticker, name in (("CL=F", "WTI_Price"), ("BZ=F", "Brent_Price")):
        raw = yf.download(ticker, start="2010-01-01", end=end, progress=False)
        if raw.empty:
            raise RuntimeError(f"Yahoo trả về dữ liệu rỗng cho {ticker}")
        close = raw["Close"]
        closes.append((close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close).rename(name))
    prices = pd.concat(closes, axis=1)
    prices.to_csv(cache)
    return prices


raw = download_prices() if "--refresh" in sys.argv else pd.read_csv(cache, index_col=0)
print(
    f"{len(raw)} dòng, {raw.index.min()} -> {raw.index.max()} ({'Yahoo' if '--refresh' in sys.argv else cache.name})"
)

# ------------------------------------------------------------------------------
# BƯỚC 3: TIỀN XỬ LÝ & LÀM SẠCH DỮ LIỆU
# ------------------------------------------------------------------------------
print("\n=== [2/5] TIỀN XỬ LÝ & LÀM SẠCH DỮ LIỆU ===")
df = raw.copy()
df.index = pd.to_datetime(df.index)
df.index.name = "Date"
df = df.sort_index()
df = df[~df.index.duplicated(keep="first")]

note(f"Số quan sát thô (sau khi gộp WTI và Brent): {len(df)}")
note("Số giá trị thiếu (NaN) trước khi làm sạch:\n" + df.isna().sum().to_string())

# Lấp tối đa 3 phiên liên tiếp (ngày lễ lệch lịch giữa hai thị trường), phần còn lại bỏ
df = df.ffill(limit=3).dropna()

# Phát hiện giá <= 0 (không thể tính % thay đổi trên giá âm hoặc bằng 0)
bad = df[(df[["WTI_Price", "Brent_Price"]] <= 0).any(axis=1)]
note(f"Số phiên có giá <= 0: {len(bad)}")
if len(bad):
    note(bad[["WTI_Price", "Brent_Price"]].to_string())

# Chuỗi giá HỢP LỆ (giá <= 0 -> NaN). Mọi tính toán return/cực trị/MA đều dựa trên chuỗi này.
df["WTI_Valid"] = df["WTI_Price"].where(df["WTI_Price"] > 0)
df["Brent_Valid"] = df["Brent_Price"].where(df["Brent_Price"] > 0)

df["Year"] = df.index.year
df["Month_No"] = df.index.month
df["Week_No"] = df.index.isocalendar().week.astype(int)

note(f"Kích thước dữ liệu sạch: {df.shape} | {df.index.min().date()} -> {df.index.max().date()}")

# ------------------------------------------------------------------------------
# BƯỚC 4: PHÂN TÍCH THỐNG KÊ MÔ TẢ & TÍNH TOÁN CHỈ SỐ
# ------------------------------------------------------------------------------
print("\n=== [3/5] THỐNG KÊ MÔ TẢ & CHỈ SỐ TÀI CHÍNH ===")
# Tỷ suất sinh lời ngày (phiên có giá không hợp lệ và phiên ngay sau đó -> NaN)
df["WTI_Return"] = df["WTI_Valid"].pct_change(fill_method=None)
df["Brent_Return"] = df["Brent_Valid"].pct_change(fill_method=None)

# Trung bình động và độ biến động 20 ngày quy năm (min_periods để chịu được vài ô NaN)
df["WTI_MA20"] = df["WTI_Valid"].rolling(20, min_periods=15).mean()
df["WTI_MA50"] = df["WTI_Valid"].rolling(50, min_periods=40).mean()
df["WTI_Volatility_20d"] = df["WTI_Return"].rolling(20, min_periods=15).std() * np.sqrt(252)

# 4.1 Thống kê mô tả (thêm độ lệch, độ nhọn)
desc = df[["WTI_Valid", "Brent_Valid", "WTI_Return", "Brent_Return"]].describe().T
desc["skew"] = df[["WTI_Valid", "Brent_Valid", "WTI_Return", "Brent_Return"]].skew()
desc["kurtosis"] = df[["WTI_Valid", "Brent_Valid", "WTI_Return", "Brent_Return"]].kurt()
desc.to_csv(os.path.join(OUT, "bang_thong_ke_mo_ta.csv"))
print("\n--- Bảng thống kê mô tả ---")
print(desc.round(4))

# 4.2 Phân phối xác suất biến động ngày
rows = {}
for name, col in [("WTI", "WTI_Return"), ("Brent", "Brent_Return")]:
    r = df[col].dropna()
    n = len(r)
    rows[name] = {
        "So_phien": n,
        "Trong [-1%,+1%] (%)": 100 * ((r > -0.01) & (r < 0.01)).sum() / n,
        "Trong [-3%,+3%] (%)": 100 * ((r > -0.03) & (r < 0.03)).sum() / n,
        "Trong [-5%,+5%] (%)": 100 * ((r > -0.05) & (r < 0.05)).sum() / n,
        "Tang soc > +5% (%)": 100 * (r > 0.05).sum() / n,
        "Giam soc < -5% (%)": 100 * (r < -0.05).sum() / n,
        "So phien tang soc": int((r > 0.05).sum()),
        "So phien giam soc": int((r < -0.05).sum()),
    }
band = pd.DataFrame(rows)
band.to_csv(os.path.join(OUT, "bang_xac_suat_bien_dong.csv"))
print("\n--- Phân phối xác suất biến động ngày ---")
print(band.round(2))

# 4.3 Các mốc cực đoan (trên chuỗi hợp lệ) cho cả WTI và Brent
ext = []
for c in ["WTI", "Brent"]:
    p, r = df[f"{c}_Valid"], df[f"{c}_Return"]
    ext += [
        (c, "Giá cao nhất (USD)", p.idxmax().date(), p.max()),
        (c, "Giá thấp nhất hợp lệ (USD)", p.idxmin().date(), p.min()),
        (c, "Phiên tăng mạnh nhất (%)", r.idxmax().date(), r.max() * 100),
        (c, "Phiên giảm mạnh nhất (%)", r.idxmin().date(), r.min() * 100),
    ]
extremes = pd.DataFrame(ext, columns=["Hang_hoa", "Chi_tieu", "Ngay", "Gia_tri"])
extremes.to_csv(os.path.join(OUT, "bang_moc_cuc_doan.csv"), index=False)
print("\n--- Các mốc cực đoan lịch sử ---")
print(extremes.round(2).to_string(index=False))

# 4.4 Chuỗi TUẦN và THÁNG liên tục (bỏ kỳ chưa kết thúc) -> dùng cho pivot & xác suất
last_day = df.index.max()

W = df[["WTI_Valid", "Brent_Valid"]].resample("W-FRI").mean()
if last_day < W.index[-1]:  # tuần cuối chưa đến thứ Sáu -> bỏ
    W = W.iloc[:-1]
iso = W.index.isocalendar()
W["Year"], W["Week_No"] = iso.year.astype(int).values, iso.week.astype(int).values
W = W[W["Week_No"] <= 52]  # bỏ tuần 53 (rất ít quan sát)

Mn = df[["WTI_Valid", "Brent_Valid"]].groupby(df.index.to_period("M")).mean()
if last_day < (last_day + pd.offsets.MonthEnd(0)):  # tháng cuối chưa kết thúc -> bỏ
    Mn = Mn.iloc[:-1]

# 4.5 Pivot theo TUẦN: giá trung bình (tuần x năm) và xác suất tăng/giảm theo tuần
for c in ["WTI", "Brent"]:
    pv = W.pivot_table(values=f"{c}_Valid", index="Week_No", columns="Year", aggfunc="mean")
    pv.to_csv(os.path.join(OUT, f"pivot_gia_tb_tuan_x_nam_{c}.csv"))

wk_stats = {}
for c in ["WTI", "Brent"]:
    ret = W[f"{c}_Valid"].pct_change(fill_method=None)
    t = pd.DataFrame({"Week_No": W["Week_No"], "ret": ret}).dropna()
    g = t.groupby("Week_No")["ret"]
    wk_stats[f"{c}_P_tang(%)"] = g.apply(lambda x: (x > 0).mean() * 100)
    wk_stats[f"{c}_P_giam(%)"] = g.apply(lambda x: (x < 0).mean() * 100)
    wk_stats[f"{c}_TB_ty_suat(%)"] = g.mean() * 100
    wk_stats[f"{c}_So_nam"] = g.count()
prob_weekly = pd.DataFrame(wk_stats)
prob_weekly.to_csv(os.path.join(OUT, "bang_xac_suat_tang_giam_theo_tuan.csv"))

# Chỉ số mùa vụ theo tuần: quy về 100 tại tuần đầu mỗi năm rồi mới lấy trung bình [Sửa 3]
for c in ["WTI", "Brent"]:
    W[f"{c}_Idx"] = W[f"{c}_Valid"] / W.groupby("Year")[f"{c}_Valid"].transform("first") * 100
season_week = W.groupby("Week_No")[["WTI_Idx", "Brent_Idx"]].mean()
season_week.to_csv(os.path.join(OUT, "bang_chi_so_mua_vu_tuan.csv"))

# 4.6 Pivot theo THÁNG: xác suất tăng/giảm trên chuỗi liên tục [Sửa 2]
mon_stats, heat = {}, {}
for c in ["WTI", "Brent"]:
    mom = Mn[f"{c}_Valid"].pct_change(fill_method=None).dropna()
    t = pd.DataFrame({"Year": mom.index.year, "Month": mom.index.month, "ret": mom.values})
    g = t.groupby("Month")["ret"]
    mon_stats[f"{c}_P_tang(%)"] = g.apply(lambda x: (x > 0).mean() * 100)
    mon_stats[f"{c}_P_giam(%)"] = g.apply(lambda x: (x < 0).mean() * 100)
    mon_stats[f"{c}_TB_ty_suat(%)"] = g.mean() * 100
    mon_stats[f"{c}_So_nam"] = g.count()
    heat[c] = t.pivot(index="Month", columns="Year", values="ret") * 100
    heat[c].to_csv(os.path.join(OUT, f"pivot_ty_suat_thang_x_nam_{c}.csv"))
    pv = Mn[f"{c}_Valid"].to_frame("p")
    pv["Year"], pv["Month"] = pv.index.year, pv.index.month
    pv.pivot(index="Month", columns="Year", values="p").to_csv(
        os.path.join(OUT, f"pivot_gia_tb_thang_x_nam_{c}.csv")
    )
prob_monthly = pd.DataFrame(mon_stats)
prob_monthly.to_csv(os.path.join(OUT, "bang_xac_suat_tang_giam_theo_thang.csv"))
print("\n--- Xác suất tăng/giảm theo tháng ---")
print(prob_monthly.round(2))

# ------------------------------------------------------------------------------
# XUẤT FILE CSV SẠCH ĐỂ BÀN GIAO
# ------------------------------------------------------------------------------
print("\n=== [4/5] LƯU FILE CSV SẠCH ===")
df.to_csv(DATA / "crude_oil_clean_daily.csv")

# Bảng tuần chuẩn KHÔNG tạo ở đây (tránh hai định nghĩa tuần khác nhau):
# xem src/data/build_dataset.py -> data/processed/weekly_dataset.csv (chỉ tuần đã kết thúc, ghép COT theo ngày công bố)
print("Đã lưu: data/processed/crude_oil_clean_daily.csv (đầu vào của build_dataset.py)")

# ------------------------------------------------------------------------------
# BƯỚC 5: TRỰC QUAN HÓA & LƯU ẢNH BIỂU ĐỒ (DPI=300 CHO BÁO CÁO WORD)
# ------------------------------------------------------------------------------
print("\n=== [5/5] ĐANG VẼ VÀ LƯU CÁC BIỂU ĐỒ ===")

# Hình 3.1: Diễn biến giá (vẽ giá gốc để thấy cú rơi xuống giá âm) + MA50 trên chuỗi hợp lệ
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df.index, df["Brent_Price"], label="Giá dầu Brent (USD/thùng)", alpha=0.85)
ax.plot(df.index, df["WTI_Price"], label="Giá dầu WTI (USD/thùng)", alpha=0.85)
ax.plot(df.index, df["WTI_MA50"], label="WTI MA50 (xu hướng trung hạn)", ls="--", color="black", alpha=0.7)
if len(bad):
    d0 = bad.index[0]
    ax.annotate(
        "20/04/2020: WTI giá âm\n(loại khỏi phép tính tỷ suất)",
        xy=(d0, bad["WTI_Price"].iloc[0]),
        xytext=(pd.Timestamp("2016-09-01"), -25),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
        ha="center",
        fontsize=9,
    )
ax.axhline(0, color="gray", lw=0.8)
ax.set_title("Diễn biến giá dầu thô Brent và WTI giai đoạn 2010–2026")
ax.set_xlabel("Năm")
ax.set_ylabel("Giá (USD/thùng)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_1_gia_dau_wti_brent.png"), dpi=300)
plt.close(fig)

# Hình 3.2: Phân phối giá và lợi suất ngày
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(df["Brent_Valid"].dropna(), bins=60, kde=True, ax=axes[0], color="steelblue")
axes[0].set_title("Phân phối giá dầu Brent (USD/thùng)")
axes[0].set_xlabel("Giá dầu (USD/thùng)")
sns.histplot(df["Brent_Return"].dropna() * 100, bins=100, kde=True, ax=axes[1], color="darkorange")
for t_ in (-5, 5):
    axes[1].axvline(t_, color="red", ls="--", lw=0.9)
axes[1].set_xlim(-15, 15)
axes[1].set_title("Phân phối tỷ suất sinh lời ngày của dầu Brent (%) — đỏ: ±5%")
axes[1].set_xlabel("Biến động ngày (%)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_2_phan_phoi_gia_va_loi_suat.png"), dpi=300)
plt.close(fig)

# Hình 3.3: Mùa vụ 52 tuần theo chỉ số (100 = tuần đầu năm) [Sửa 3]
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(season_week.index, season_week["Brent_Idx"], label="Brent (chỉ số TB)", marker="o", ms=4)
ax.plot(season_week.index, season_week["WTI_Idx"], label="WTI (chỉ số TB)", marker="s", ms=4)
ax.axhline(100, color="gray", ls="--", lw=0.8)
ax.set_title("Xu hướng giá dầu trung bình theo 52 tuần trong năm (chỉ số 100 = tuần đầu năm, 2010–2026)")
ax.set_xlabel("Tuần trong năm (Week_No)")
ax.set_ylabel("Chỉ số giá trung bình")
ax.set_xticks(range(1, 53, 2))
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_3_mua_vu_52_tuan.png"), dpi=300)
plt.close(fig)

# Hình 3.4: Heatmap % thay đổi giá trung bình tháng (Brent), tháng 1 đã có số liệu
fig, ax = plt.subplots(figsize=(15, 6))
sns.heatmap(
    heat["Brent"], cmap="RdYlGn", center=0, annot=False, linewidths=0.5, ax=ax, cbar_kws={"label": "% MoM"}
)
ax.set_title("Heatmap biến động giá dầu Brent trung bình theo tháng (% MoM)")
ax.set_xlabel("Năm")
ax.set_ylabel("Tháng trong năm")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_4_heatmap_bien_dong_thang.png"), dpi=300)
plt.close(fig)

# Hình 3.5: Xác suất tăng giá theo tháng (cột), WTI và Brent
fig, ax = plt.subplots(figsize=(14, 5))
prob_monthly[["WTI_P_tang(%)", "Brent_P_tang(%)"]].rename(
    columns={"WTI_P_tang(%)": "WTI", "Brent_P_tang(%)": "Brent"}
).plot(kind="bar", ax=ax)
ax.axhline(50, color="black", ls="--", lw=0.9, label="Ngưỡng 50%")
ax.set_title("Xác suất giá trung bình tháng tăng so với tháng trước (%)")
ax.set_xlabel("Tháng trong năm")
ax.set_ylabel("%")
ax.legend()
ax.set_xticklabels(range(1, 13), rotation=0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_5_xac_suat_tang_theo_thang.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------------------------------------
# SỐ LIỆU ĐIỀN VÀO BÁO CÁO
# ------------------------------------------------------------------------------
pm = prob_monthly
note("\n===== SỐ LIỆU CHÍNH ĐỂ ĐIỀN VÀO BÁO CÁO =====")
note(
    f"Số phiên giao dịch hợp lệ để tính tỷ suất: WTI={int(band.loc['So_phien','WTI'])}, "
    f"Brent={int(band.loc['So_phien','Brent'])}"
)
for c in ["WTI", "Brent"]:
    r = df[f"{c}_Return"].dropna()
    note(
        f"{c}: độ lệch={r.skew():.3f}; độ nhọn dư (excess kurtosis)={r.kurt():.2f}; "
        f"độ lệch chuẩn ngày={r.std()*100:.2f}%"
    )
    note(
        f"{c}: tháng xác suất tăng CAO nhất = {int(pm[f'{c}_P_tang(%)'].idxmax())} "
        f"({pm[f'{c}_P_tang(%)'].max():.1f}%), THẤP nhất = {int(pm[f'{c}_P_tang(%)'].idxmin())} "
        f"({pm[f'{c}_P_tang(%)'].min():.1f}%)"
    )
    note(
        f"{c}: số năm quan sát mỗi tháng (min-max) = {int(pm[f'{c}_So_nam'].min())}-{int(pm[f'{c}_So_nam'].max())}"
    )
    si = season_week[f"{c}_Idx"]
    note(
        f"{c}: tuần có chỉ số mùa vụ CAO nhất = {int(si.idxmax())} ({si.max():.1f}), "
        f"THẤP nhất = {int(si.idxmin())} ({si.min():.1f})"
    )
with open(os.path.join(OUT, "so_lieu_dien_bao_cao.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(notes))

print(f"\nHOÀN TẤT! Mọi bảng (.csv), ảnh (.png) và so_lieu_dien_bao_cao.txt nằm trong thư mục '{OUT}/'.")
print("Tiếp theo: python -m src.data.build_dataset")
