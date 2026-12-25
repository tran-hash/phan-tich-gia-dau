# ==============================================================================
# BO SUNG: so sanh voi phan phoi chuan, kiem dinh nhi thuc theo thang, tom tat theo nam
# Chay SAU price_eda:   python -m src.eda.extra_stats
# Dau vao : data/processed/crude_oil_clean_daily.csv, outputs/eda/pivot_ty_suat_thang_x_nam_*.csv
# Dau ra  : outputs/eda/bo_sung_*.csv
# Can them: pip install scipy
# ==============================================================================
import os
import pandas as pd
from scipy import stats

from config import DATA, OUTPUT_EDA

OUT = OUTPUT_EDA
df = pd.read_csv(DATA / "crude_oil_clean_daily.csv", index_col="Date", parse_dates=True)

# 1. Ty le phien nam trong +-k% : thuc te so voi phan phoi chuan co cung do lech chuan (trung binh = 0)
rows = []
for c in ["WTI", "Brent"]:
    r = df[f"{c}_Return"].dropna()
    sd = r.std()
    for k in (0.01, 0.03, 0.05):
        actual = ((r > -k) & (r < k)).mean() * 100
        normal = (2 * stats.norm.cdf(k / sd) - 1) * 100
        rows.append(
            {
                "Hang_hoa": c,
                "Nguong": f"+-{int(k*100)}%",
                "Thuc_te(%)": actual,
                "Chuan(%)": normal,
                "Chenh(diem %)": actual - normal,
            }
        )
pd.DataFrame(rows).to_csv(os.path.join(OUT, "bo_sung_so_sanh_phan_phoi_chuan.csv"), index=False)

# 2. Kiem dinh nhi thuc hai phia (H0: xac suat tang = 50%) cho tung thang
rows = []
for c in ["WTI", "Brent"]:
    h = pd.read_csv(os.path.join(OUT, f"pivot_ty_suat_thang_x_nam_{c}.csv"), index_col=0)
    for m in h.index:
        x = h.loc[m].dropna()
        up, n = int((x > 0).sum()), int(len(x))
        p = stats.binomtest(up, n, 0.5).pvalue
        rows.append(
            {
                "Hang_hoa": c,
                "Thang": m,
                "So_lan_tang": up,
                "So_nam": n,
                "P_tang(%)": 100 * up / n,
                "p_value": p,
                "p_hieu_chinh_Bonferroni": min(1.0, p * 12),
            }
        )
pd.DataFrame(rows).to_csv(os.path.join(OUT, "bo_sung_kiem_dinh_nhi_thuc_thang.csv"), index=False)

# 3. Tom tat theo nam
g = df.groupby("Year")
yr = pd.DataFrame(
    {
        "WTI_TB": g["WTI_Valid"].mean(),
        "Brent_TB": g["Brent_Valid"].mean(),
        "WTI_do_lech_chuan_ngay(%)": g["WTI_Return"].std() * 100,
        "WTI_so_phien_vuot_5%": g["WTI_Return"].apply(lambda x: int((x.abs() > 0.05).sum())),
        "Brent_so_phien_vuot_5%": g["Brent_Return"].apply(lambda x: int((x.abs() > 0.05).sum())),
        "So_phien": g.size(),
    }
)
yr.to_csv(os.path.join(OUT, "bo_sung_tom_tat_theo_nam.csv"))
print(pd.read_csv(os.path.join(OUT, "bo_sung_so_sanh_phan_phoi_chuan.csv")).round(2))
print(pd.read_csv(os.path.join(OUT, "bo_sung_kiem_dinh_nhi_thuc_thang.csv")).round(3).to_string())
print(yr.round(2))

# 4. Kiem tra do nhay cua chi so mua vu tuan: loai cac nam co cu soc lon (2020, 2026)
W = df[["WTI_Valid", "Brent_Valid"]].resample("W-FRI").mean()
if df.index.max() < W.index[-1]:
    W = W.iloc[:-1]
iso = W.index.isocalendar()
W["Year"], W["Week_No"] = iso.year.astype(int).values, iso.week.astype(int).values
W = W[W["Week_No"] <= 52]
res = {}
for label, ex in [("Tat_ca_nam", []), ("Bo_2020_2026", [2020, 2026])]:
    X = W[~W["Year"].isin(ex)].copy()
    for c in ["WTI", "Brent"]:
        idx = X[f"{c}_Valid"] / X.groupby("Year")[f"{c}_Valid"].transform("first") * 100
        res[f"{c}_{label}"] = idx.groupby(X["Week_No"]).mean()
sens = pd.DataFrame(res)
sens.to_csv(os.path.join(OUT, "bo_sung_mua_vu_tuan_bo_nam_soc.csv"))
print(sens.loc[[1, 10, 15, 21, 32, 41, 46, 51, 52]].round(1))
print("Tuan cao nhat:", sens.idxmax().to_dict())
print("Tuan thap nhat (tu tuan 2):", sens.loc[2:].idxmin().to_dict())
