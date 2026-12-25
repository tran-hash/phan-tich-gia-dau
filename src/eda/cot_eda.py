"""
BƯỚC 3 - EDA vị thế COT (Hình 3.6 - 3.10). Đọc data/processed/weekly_dataset.csv.
Chỉ MÔ TẢ dữ liệu; chia chế độ thị trường và backtest nằm ở src/model/.

Chạy:  python -m src.eda.cot_eda            (thêm --show nếu muốn mở cửa sổ hình)
"""

import os
import sys
import pandas as pd
import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")  # mặc định chỉ lưu ảnh
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATA, OUTPUT_EDA, Config
from src.data.data_loader import load_data
from src.model.features import calculate_features

OUT = OUTPUT_EDA
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")
CFG = Config()
WINDOW = CFG.window

# Đặc trưng lấy từ CÙNG hàm của mô hình (src/model/features.py) nên EDA và mô hình luôn cho một con số.
df = calculate_features(load_data(DATA / "weekly_dataset.csv"), CFG)
df.to_csv(os.path.join(OUT, "bang_dac_trung_tuan.csv"), index=False)

n_cot = int(df["cot_date"].notna().sum())
print(f"Số tuần: {len(df)} | có COT: {n_cot} | tuần trống COT: {len(df) - n_cot}")
print(
    f"Phân vị khả dụng từ tuần {df.loc[df.position_percentile.notna(), 'price_date'].iloc[0]:%Y-%m-%d} "
    f"(cần {WINDOW} báo cáo)"
)

# ---------------------------------------------------------------------------
# THỐNG KÊ MÔ TẢ + TƯƠNG QUAN
# ---------------------------------------------------------------------------
cols = ["net_position", "net_position_ratio", "npr_change", "weekly_return"]
desc = df[cols].describe().T
desc["skew"] = df[cols].skew()
desc.to_csv(os.path.join(OUT, "cot_descriptive_stats.csv"))
print("\nThống kê mô tả:\n", desc.round(4))

tmp = df[["net_position_ratio", "npr_change", "weekly_return"]].copy()
tmp["next_week_return"] = df["weekly_return"].shift(-1)
corr = tmp.corr().round(3)
corr.to_csv(os.path.join(OUT, "cot_correlation.csv"))
print("\nTương quan (chỉ mô tả, không kết luận nhân quả):\n", corr)

# ---------------------------------------------------------------------------
# HÌNH 3.6: giá WTI và vị thế ròng của nhà đầu cơ
# ---------------------------------------------------------------------------
x = df.dropna(subset=["net_position_ratio"])
fig, ax1 = plt.subplots(figsize=(12, 5))
ax1.plot(df["price_date"], df["close"], color="tab:blue")
ax1.set_ylabel("WTI, giá đóng cửa tuần (USD/thùng)", color="tab:blue")
ax2 = ax1.twinx()
ax2.plot(x["price_date"], x["net_position_ratio"] * 100, color="tab:red", lw=1)
ax2.axhline(0, color="gray", ls="--", lw=0.8)
ax2.set_ylabel("Vị thế ròng đầu cơ / Open Interest (%)", color="tab:red")
ax2.grid(False)
ax1.set_title("Giá WTI và vị thế ròng của nhà đầu cơ (non-commercial)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_6_gia_vs_vi_the.png"), dpi=300)

# ---------------------------------------------------------------------------
# HÌNH 3.7: phân vị 104 báo cáo với ngưỡng 20% / 80%
# ---------------------------------------------------------------------------
p = df.dropna(subset=["position_percentile"])
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(p["price_date"], p["position_percentile"], color="tab:purple")
ax.axhspan(0.8, 1, color="tab:green", alpha=0.10)
ax.axhspan(0, 0.2, color="tab:red", alpha=0.10)
for t in (0.2, 0.8):
    ax.axhline(t, ls="--", color="gray", lw=0.9)
ax.set_title("Phân vị vị thế ròng trong cửa sổ 104 báo cáo (vùng xanh > 80%, vùng đỏ < 20%)")
ax.set_ylabel("Phân vị (0-1)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_7_phan_vi_104_tuan.png"), dpi=300)
print(
    f"\nTuần phân vị > 0,8: {int((p.position_percentile > 0.8).sum())}/{len(p)} | "
    f"< 0,2: {int((p.position_percentile < 0.2).sum())}/{len(p)}"
)

# ---------------------------------------------------------------------------
# HÌNH 3.8: phân phối tỷ lệ vị thế ròng
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.histplot(x["net_position_ratio"] * 100, bins=40, kde=True, ax=ax, color="tab:red")
ax.set_title("Phân phối tỷ lệ vị thế ròng / Open Interest (%)")
ax.set_xlabel("%")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_8_phan_phoi_vi_the.png"), dpi=300)

# ---------------------------------------------------------------------------
# HÌNH 3.9: dòng thời gian COT - vì sao KHÔNG được dùng giá đóng cửa thứ Sáu cùng tuần
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 3.2))
ev = [
    (0, "Thứ Ba\nGhi nhận vị thế\n(cot_date)", "tab:blue"),
    (3, "Thứ Sáu\nGiá thanh toán WTI\n(trước 15:30 ET)", "tab:gray"),
    (3.15, "Thứ Sáu 15:30 ET\nCFTC công bố\n(release_date)", "tab:red"),
    (10, "Thứ Sáu tuần sau\nGiá đóng cửa tuần kế tiếp\n= giá THỰC THI", "tab:green"),
]
ax.axhline(0, color="black", lw=1)
for i, (d, label, col) in enumerate(ev):
    ax.plot(d, 0, "o", color=col, ms=11)
    ax.text(
        d,
        0.25 if i % 2 == 0 else -0.25,
        label,
        ha="center",
        va="bottom" if i % 2 == 0 else "top",
        fontsize=9,
        color=col,
    )
ax.annotate("", xy=(10, 0.02), xytext=(3.15, 0.02), arrowprops=dict(arrowstyle="->", color="green", lw=1.5))
ax.text(6.6, 0.07, "tín hiệu chỉ được dùng từ đây", ha="center", fontsize=9, color="green")
ax.set_xlim(-1.5, 11.5)
ax.set_ylim(-1, 1)
ax.axis("off")
ax.set_title("Quy tắc thời gian: ghép COT theo tuần CÔNG BỐ, thực thi ở giá tuần kế tiếp")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_9_dong_thoi_gian_COT.png"), dpi=300)

# ---------------------------------------------------------------------------
# HÌNH 3.10: độ trễ công bố COT theo thời gian - các đợt trễ bất thường do CFTC thông báo
# ---------------------------------------------------------------------------
cot = pd.read_csv(DATA / "cot_clean.csv", parse_dates=["cot_date", "release_date"])
cot["lag"] = (cot.release_date - cot.cot_date).dt.days
fig, ax = plt.subplots(figsize=(12, 4.2))
style = {
    "estimated": ("lightgray", "Quy tắc thường (thứ Ba -> thứ Sáu)"),
    "official": ("tab:red", "CFTC nêu đúng ngày (ngoại lệ)"),
    "bounded": ("tab:orange", "CFTC chỉ nêu tuần (chặn trên)"),
    "modeled": ("tab:purple", "Mô phỏng hàng đợi (thận trọng)"),
}
for k, (col, lab) in style.items():
    x = cot[cot.release_basis == k]
    ax.scatter(x.cot_date, x.lag, s=14 if k == "estimated" else 26, color=col, label=f"{lab} (n={len(x)})")
for yr, txt in [
    ("2013-10-15", "Shutdown\n2013"),
    ("2019-01-15", "Shutdown\n2018-19"),
    ("2023-02-20", "Sự cố\nION 2023"),
    ("2025-11-01", "Shutdown\n2025"),
]:
    ax.annotate(
        txt, (pd.Timestamp(yr) - pd.Timedelta(days=150), cot.lag.max() * 0.9), ha="center", fontsize=8
    )
ax.set_ylabel("Độ trễ công bố (ngày)")
ax.set_xlabel("Ngày ghi nhận vị thế (cot_date)")
ax.set_title(
    "Độ trễ giữa ghi nhận và công bố COT: 3 ngày là bình thường, đợt trễ tới ~50 ngày do ngừng hoạt động"
)
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.01, 0.82))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hinh_3_10_do_tre_cong_bo_COT.png"), dpi=300)

if "--show" in sys.argv:
    plt.show()
print("\nHOAN TAT phan COT. Hinh 3.6-3.10 va bang nam trong thu muc outputs/eda/")
