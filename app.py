"""Dashboard phân tích giá dầu thô WTI/Brent và vị thế COT. Chạy: streamlit run app.py."""

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import DATA, Config, LABELS, REGIMES
from src.data.data_loader import load_data
from src.model.pipeline import build_model, evaluate
from src.model.significance import trade_significance
from src.model.sensitivity import sensitivity_analysis
from src.model.analysis_summary import (
    COT_STRATEGIES,
    NOT_DEFINED,
    NOT_APPLICABLE,
    strategy_diagnostics,
    backtest_commentary,
    sensitivity_summary,
)

st.set_page_config(page_title="Phân tích giá dầu thô", page_icon="📊", layout="wide")
CFG = Config()
COLORS = {
    "WTI": "#087F8C",
    "Brent": "#B7791F",
    "M0": "#64748B",
    "M1": "#2563EB",
    "M2": "#0F9D79",
    "M3": "#D97706",
    "M4": "#9333EA",
}
REGIME_NAMES = {
    "bullish_buildup": "Tích lũy mua",
    "bullish_unwind": "Tháo vị thế mua",
    "bearish_buildup": "Tích lũy bán",
    "bearish_unwind": "Tháo vị thế bán",
    "neutral": "Trung tính",
    "unavailable": "Chưa đủ dữ liệu",
}
REGIME_COLORS = dict(
    zip(REGIME_NAMES.values(), ["#15803D", "#EAB308", "#B91C1C", "#2563EB", "#94A3B8", "#CBD5E1"])
)
METRIC_NAMES = {
    "strategy": "Chiến lược",
    "trades": "Số lệnh",
    "win_rate": "Tỷ lệ thắng",
    "average_return": "LN/lệnh TB",
    "median_return": "LN/lệnh trung vị",
    "cumulative_return": "LN tích lũy",
    "max_drawdown": "Sụt giảm tối đa",
    "sharpe": "Sharpe",
    "cagr": "CAGR",
    "exposure": "Tỷ lệ nắm giữ",
}
PERCENT_COLS = [
    "win_rate",
    "average_return",
    "median_return",
    "cumulative_return",
    "max_drawdown",
    "cagr",
    "exposure",
]


@st.cache_data(show_spinner=False)
def read_inputs(weekly_mtime, daily_mtime, cot_mtime, extra_mtime):
    weekly = load_data(DATA / "weekly_dataset.csv")
    daily = pd.read_csv(DATA / "price_daily_clean.csv", parse_dates=["price_date"]).sort_values("price_date")
    cot = pd.read_csv(DATA / "cot_clean.csv", parse_dates=["cot_date", "release_date"])
    extra = pd.read_csv(DATA / "weekly_extended.csv", parse_dates=["price_date", "cot_date", "release_date"])
    if (
        daily.empty
        or daily.price_date.duplicated().any()
        or daily[["close", "brent_close"]].isna().any().any()
    ):
        raise ValueError("Dữ liệu giá ngày không hợp lệ.")
    daily = daily.rename(columns={"close": "WTI", "brent_close": "Brent"}).reset_index(drop=True)
    for col in ["WTI", "Brent"]:
        prev = daily[col].shift(1)
        daily[col + "_return"] = (daily[col] / prev - 1).where((prev > 0) & (daily[col] > 0))
        daily[col + "_MA20"] = daily[col].rolling(20).mean()
        daily[col + "_MA50"] = daily[col].rolling(50).mean()
        daily[col + "_vol"] = daily[col + "_return"].rolling(20).std() * np.sqrt(252)
    return weekly, daily, cot, extra


@st.cache_data(show_spinner=False)
def cached_model(weekly):
    return build_model(weekly, CFG)


@st.cache_data(show_spinner=False)
def cached_eval(model, start, end):
    return evaluate(model, CFG, start, end)


@st.cache_data(show_spinner=False)
def cached_sensitivity(weekly, split):
    start, end = (None, "2020-12-31") if split == "development" else ("2021-01-01", "2022-12-31")
    return sensitivity_analysis(weekly, CFG, start, end)


def chart(fig, percent=False, height=365, hovermode="x unified"):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=38, b=10),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        hovermode=hovermode,
        font=dict(size=12),
    )
    if percent:
        fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": False})


def line(d, cols, ylabel, names=None, percent=False, height=365):
    names = names or {c: c for c in cols}
    fig = go.Figure()
    for i, c in enumerate(cols):
        label = names[c]
        fig.add_scatter(
            x=d.price_date,
            y=d[c],
            name=label,
            mode="lines",
            connectgaps=False,
            line=dict(
                color=COLORS.get(label, ["#087F8C", "#B7791F", "#64748B", "#9333EA"][i % 4]), width=1.65
            ),
        )
    fig.update_layout(yaxis_title=ylabel, xaxis_title=None)
    chart(fig, percent, height)


def fmt(value, digits=2):
    return NOT_DEFINED if pd.isna(value) else f"{value:.{digits}%}"


def date_fmt(value):
    return pd.Timestamp(value).strftime("%d/%m/%Y")


def date_filter(d, key):
    lo, hi = d.price_date.min().date(), d.price_date.max().date()
    span = st.slider(
        "Khoảng thời gian", min_value=lo, max_value=hi, value=(lo, hi), format="DD/MM/YYYY", key=key
    )
    return d.loc[d.price_date.between(pd.Timestamp(span[0]), pd.Timestamp(span[1]))].copy()


def display_table(d, percentages=(), names=None, decimals=2):
    x = d.copy()
    for c in percentages:
        if c in x:
            x[c] = x[c].map(fmt)
    for c in x.select_dtypes(include=["number"]).columns:
        x[c] = x[c].round(decimals)
    for c in x.select_dtypes(include=["datetime"]).columns:
        x[c] = x[c].dt.strftime("%d/%m/%Y")
    st.dataframe(x.rename(columns=names or {}), hide_index=True, width="stretch")


def download(d, filename, label="Tải bảng CSV"):
    st.download_button(
        label, d.to_csv(index=False).encode("utf-8-sig"), file_name=filename, mime="text/csv", key=filename
    )


def metric_table(metrics, diagnostic):
    """Bảng hiển thị có trạng thái rõ ràng; CSV gốc vẫn giữ kiểu số."""
    d = metrics.merge(diagnostic[["strategy", "signals", "status"]], on="strategy", how="left")

    def val(row, col):
        x = row[col]
        if pd.isna(x):
            return (
                NOT_APPLICABLE
                if row.strategy == "M0"
                and col in ("trades", "signals", "win_rate", "average_return", "median_return")
                else NOT_DEFINED
            )
        if col in ("trades", "signals"):
            return str(int(x))
        return fmt(x) if col in PERCENT_COLS else f"{x:.2f}"

    fields = [
        "signals",
        "trades",
        "status",
        "cumulative_return",
        "max_drawdown",
        "win_rate",
        "average_return",
        "median_return",
        "sharpe",
        "cagr",
        "exposure",
    ]
    displayed = []
    for _, row in d.iterrows():
        displayed.append(
            {
                "strategy": row.strategy + " – " + LABELS[row.strategy],
                **{col: val(row, col) for col in fields if col != "status"},
                "status": "Đối chứng mua và giữ" if row.strategy == "M0" else row.status,
            }
        )
    names = {**METRIC_NAMES, "signals": "Số tín hiệu", "status": "Trạng thái"}
    st.dataframe(
        pd.DataFrame(displayed)[["strategy"] + fields].rename(columns=names), hide_index=True, width="stretch"
    )


def backtest_period_picker():
    scope = st.radio(
        "Phạm vi đánh giá",
        ["Kiểm định chính · 2023–2025", "Phát triển / xác thực / toàn kỳ", "Giai đoạn 2026 · từ 01/01/2026"],
        horizontal=True,
        key="backtest_scope",
    )
    if scope.startswith("Kiểm định chính"):
        st.caption("Kỳ kiểm định chính của nhóm: tham số cố định từ trước, không tối ưu trên kỳ này.")
        return cached_eval(model, "2023-01-01", "2025-12-31")
    if scope.startswith("Giai đoạn 2026"):
        st.subheader("Giai đoạn 2026")
        st.caption(
            "Dữ liệu từ 01/01/2026 đến tuần cuối. Giai đoạn ngắn, có cú sốc nguồn cung; ít lệnh nên chỉ để tham khảo."
        )
        return cached_eval(model, "2026-01-01", str(df.price_date.max().date()))
    opts = {
        "Phát triển · đến 2020": (None, "2020-12-31"),
        "Xác thực · 2021–2022": ("2021-01-01", "2022-12-31"),
        "Toàn kỳ · 2012 đến nay": (None, str(df.price_date.max().date())),
    }
    period = st.selectbox("Giai đoạn", list(opts), key="backtest_other_period")
    st.caption(
        "Kỳ phát triển, xác thực và toàn kỳ; không phải kỳ kiểm định chính. Toàn kỳ có nhiều lệnh nhất nên dùng để xét ý nghĩa thống kê."
    )
    return cached_eval(model, *opts[period])


def sensitivity_heatmap(rows, metric, all_strategies):
    """Ma trận có cả số 0 và nhãn không xác định, không biến mất khi không có lệnh."""
    r = rows.copy()
    r["Cấu hình"] = r.apply(
        lambda x: f"{int(x.window)}B / {int(round(x.threshold*100))}% / {int(x.hold)}T", axis=1
    )
    r["Cửa sổ/ngưỡng"] = r.apply(
        lambda x: f"{int(x.window)} báo cáo / {int(round(x.threshold*100))}%", axis=1
    )
    if all_strategies:
        y, x = "strategy", "Cấu hình"
        ys = list(COT_STRATEGIES)
        xs = r.sort_values(["window", "threshold", "hold"])["Cấu hình"].drop_duplicates().tolist()
        ylabel, xlabel = "Chiến lược", "Cấu hình (B: báo cáo; T: tuần giữ)"
    else:
        y, x = "Cửa sổ/ngưỡng", "hold"
        ys = r.sort_values(["window", "threshold"])["Cửa sổ/ngưỡng"].drop_duplicates().tolist()
        xs = [2, 4, 8]
        ylabel, xlabel = "Cửa sổ / ngưỡng phân vị trên", "Số tuần giữ"
    values = r.pivot(index=y, columns=x, values=metric).reindex(index=ys, columns=xs)
    trades = r.pivot(index=y, columns=x, values="trades").reindex(index=ys, columns=xs)
    pct = metric in PERCENT_COLS
    z = values.to_numpy(dtype=float) * (100 if pct else 1)
    finite = z[np.isfinite(z)]
    if not finite.size:
        st.info(
            "Chỉ tiêu không xác định ở tất cả cấu hình đang chọn. Xem số lệnh hoặc lợi suất tích lũy để kiểm tra."
        )
        return
    labels = []
    for i in range(len(ys)):
        row_labels = []
        for j in range(len(xs)):
            v = z[i, j]
            if not np.isfinite(v):
                row_labels.append("")
            elif metric == "trades":
                row_labels.append(str(int(v)))
            else:
                row_labels.append(f"{v:.2f}" + ("%" if pct else "") + ("*" if trades.iloc[i, j] == 0 else ""))
        labels.append(row_labels)
    sequential = metric in ("trades", "win_rate")
    bound = max(float(np.abs(finite).max()), 1e-9)
    fig = go.Figure(
        go.Heatmap(
            x=[str(v) for v in xs],
            y=ys,
            z=z,
            text=labels,
            texttemplate="%{text}",
            customdata=trades.to_numpy(),
            colorscale="Blues" if sequential else "RdBu",
            zmin=0 if sequential else -bound,
            zmax=max(bound, 1.0) if sequential else bound,
            colorbar=dict(title=METRIC_NAMES[metric] + (" (%)" if pct else "")),
            hovertemplate="%{y}<br>%{x}<br>Giá trị: %{z:.2f}<br>Số lệnh: %{customdata:.0f}<extra></extra>",
            hoverongaps=False,
        )
    )
    for i in range(len(ys)):
        for j in range(len(xs)):
            if not np.isfinite(z[i, j]):
                fig.add_annotation(
                    x=str(xs[j]), y=ys[i], text="KXĐ", showarrow=False, font=dict(color="#64748B")
                )
    fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel)
    fig.update_xaxes(type="category", tickangle=-35 if all_strategies else 0)
    fig.update_yaxes(autorange="reversed")
    chart(fig, height=390 if all_strategies else 320, hovermode="closest")
    st.caption(
        "(*) Không phát sinh giao dịch; KXĐ = Không xác định. Giá trị 0 ở cấu hình đứng ngoài không chứng minh hiệu quả."
    )


def period_picker(key):
    periods = {
        "Kiểm định chính · 2023–2025": ("2023-01-01", "2025-12-31"),
        "Phát triển · đến 2020": (None, "2020-12-31"),
        "Xác thực · 2021–2022": ("2021-01-01", "2022-12-31"),
        "Toàn kỳ · 2012 đến nay": (None, str(df.price_date.max().date())),
        "Giai đoạn 2026 · từ 01/01/2026": ("2026-01-01", str(df.price_date.max().date())),
    }
    period = st.selectbox("Giai đoạn đánh giá", list(periods), key=key)
    if period.startswith("Kiểm định"):
        st.caption(
            "Giai đoạn kiểm định theo cách chia tập của nhóm; tham số cố định từ trước, không tối ưu trên kỳ này."
        )
    elif period.startswith("Giai đoạn 2026"):
        st.caption("Giai đoạn ngắn, có cú sốc nguồn cung; rất ít giao dịch nên chỉ để tham khảo.")
    elif period.startswith("Toàn bộ"):
        st.caption(
            "Toàn kỳ gồm cả kỳ phát triển nên một phần đã được quan sát khi xây mô hình; dùng để xét ý nghĩa thống kê với nhiều lệnh hơn, không thay cho kỳ kiểm định chính."
        )
    start, end = periods[period]
    return cached_eval(model, start, end)


try:
    inputs = [
        DATA / "weekly_dataset.csv",
        DATA / "price_daily_clean.csv",
        DATA / "cot_clean.csv",
        DATA / "weekly_extended.csv",
    ]
    df, daily, cot, extra = read_inputs(*(p.stat().st_mtime_ns for p in inputs))
    model = cached_model(df)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Không thể đọc bộ dữ liệu tuần: {exc}. Chạy lại: python run_all.py")
    st.stop()

st.sidebar.title("Phân tích giá dầu thô")
page = st.sidebar.radio(
    "Nội dung",
    [
        "Tổng quan",
        "Phân tích giá",
        "Vị thế COT",
        "Mô hình & tín hiệu",
        "Backtesting",
        "Độ nhạy",
        "Dữ liệu & tài liệu",
    ],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.caption("WTI · Brent · CFTC COT")
st.sidebar.caption(f"{date_fmt(daily.price_date.min())} – {date_fmt(daily.price_date.max())}")
st.sidebar.caption("Dữ liệu: Yahoo Finance + CFTC • Python / Streamlit")
st.title(page)


if page == "Tổng quan":
    st.markdown(
        "**Mục tiêu:** Phân tích biến động giá dầu WTI và Brent, tìm hiểu mối liên hệ giữa vị thế đầu cơ COT và lợi suất WTI tương lai, sau đó đánh giá các chiến lược giao dịch theo trạng thái thị trường."
    )
    a, b, c, d = st.columns(4)
    a.metric("Giá WTI cuối mẫu", f"{daily.WTI.iloc[-1]:.2f} USD/thùng")
    b.metric("Giá Brent cuối mẫu", f"{daily.Brent.iloc[-1]:.2f} USD/thùng")
    c.metric("Quan sát giá ngày", f"{len(daily):,}")
    d.metric("Tuần có COT", f"{df.cot_date.notna().sum():,}/{len(df):,}")
    st.caption(
        f"Giá ngày chốt {date_fmt(daily.price_date.max())}; dữ liệu tuần chốt {date_fmt(df.price_date.max())}. Giá hợp đồng tương lai gần hạn liên tục, không phải giá giao ngay."
    )
    st.subheader("Diễn biến giá dầu")
    line(daily, ["WTI", "Brent"], "USD/thùng", height=440)
    st.subheader("Kết quả kiểm định 2023–2025")
    r = cached_eval(model, "2023-01-01", "2025-12-31")
    m = r["metrics"].set_index("strategy")
    for col, strategy in zip(st.columns(5), LABELS):
        col.metric(strategy + " · " + LABELS[strategy], fmt(m.loc[strategy, "cumulative_return"]))
    st.caption("M0 là đối chứng; M1–M4 được so sánh ngang nhau.")
    st.caption(
        "Lợi suất tích lũy sau chi phí giả định, không đòn bẩy; không chọn mô hình chỉ dựa trên tập kiểm định."
    )
    st.subheader("Quy trình nghiên cứu")
    st.markdown(
        "Giá WTI/Brent và COT → Làm sạch, ghép theo ngày công bố → Thống kê mô tả → Phân loại trạng thái COT → Tín hiệu và kiểm định chiến lược → Đánh giá độ nhạy."
    )


elif page == "Phân tích giá":
    d = date_filter(daily, "price_range")
    oil = st.radio("Loại dầu để phân tích lợi suất", ["WTI", "Brent"], horizontal=True)
    if d.empty:
        st.warning("Không có phiên giao dịch trong khoảng đã chọn.")
        st.stop()
    r = d[oil + "_return"].dropna()
    a, b, c, e = st.columns(4)
    a.metric("Giá trung bình", f"{d[oil].mean():.2f} USD")
    b.metric("Giá thấp nhất", f"{d[oil].min():.2f} USD")
    c.metric("Giá cao nhất", f"{d[oil].max():.2f} USD")
    e.metric("Biến động năm hóa", fmt(r.std() * np.sqrt(252)))
    st.subheader("Xu hướng giá và đường trung bình động")
    line(d, ["WTI", "Brent"], "USD/thùng")
    line(
        d,
        [oil, oil + "_MA20", oil + "_MA50"],
        "USD/thùng",
        {oil: oil, oil + "_MA20": "MA 20 phiên", oil + "_MA50": "MA 50 phiên"},
    )
    st.subheader("Lợi suất và biến động")
    st.caption(
        "Lợi suất đơn = Pₜ/Pₜ₋₁ − 1; không tính lợi suất khi một trong hai giá ≤ 0. Giá âm vẫn xuất hiện trên biểu đồ giá. MA và biến động sử dụng lịch sử trước khoảng lọc."
    )
    line(d, [oil + "_return"], "Lợi suất ngày", {oil + "_return": oil}, percent=True)
    line(d, [oil + "_vol"], "Biến động 20 phiên, năm hóa", {oil + "_vol": oil}, percent=True)
    if len(r):
        left, right = st.columns(2)
        with left:
            st.markdown("**Phân phối lợi suất ngày**")
            fig = px.histogram(
                x=r,
                nbins=75,
                labels={"x": "Lợi suất ngày", "y": "Số phiên"},
                color_discrete_sequence=[COLORS[oil]],
            )
            fig.update_xaxes(tickformat=".1%")
            chart(fig)
        with right:
            st.markdown("**Xác suất biến động mạnh**")
            mu, sigma = r.mean(), r.std()

            def normal_tail(t):
                if not np.isfinite(sigma) or sigma <= 0:
                    return np.nan
                return 0.5 * (
                    math.erfc((t - mu) / (sigma * math.sqrt(2)))
                    + math.erfc((t + mu) / (sigma * math.sqrt(2)))
                )

            tails = pd.DataFrame(
                [
                    {
                        "Ngưỡng": f"{t:.0%}",
                        "Số phiên": int((r.abs() > t).sum()),
                        "Thực nghiệm": (r.abs() > t).mean(),
                        "Tham chiếu chuẩn": normal_tail(t),
                    }
                    for t in (0.01, 0.03, 0.05, 0.10)
                ]
            )
            display_table(tails, ["Thực nghiệm", "Tham chiếu chuẩn"])
            st.caption(
                f"{len(r):,} lợi suất hợp lệ; xác suất là tần suất lịch sử, không phải dự báo xác suất chính xác trong tương lai."
            )
            st.markdown(
                f"**Tăng mạnh nhất:** {fmt(r.max())} ({date_fmt(daily.loc[r.idxmax(), 'price_date'])})  \n**Giảm mạnh nhất:** {fmt(r.min())} ({date_fmt(daily.loc[r.idxmin(), 'price_date'])})"
            )
    st.subheader("Thống kê mô tả WTI và Brent")
    summary = []
    for asset in ["WTI", "Brent"]:
        rr = d[asset + "_return"].dropna()
        summary.append(
            {
                "Dầu": asset,
                "Số giá": d[asset].count(),
                "TB giá (USD)": d[asset].mean(),
                "Trung vị": d[asset].median(),
                "Min": d[asset].min(),
                "Max": d[asset].max(),
                "TB lợi suất": rr.mean(),
                "Độ lệch chuẩn ngày": rr.std(),
                "Tỷ lệ phiên tăng": (rr > 0).mean() if len(rr) else np.nan,
                "Số lợi suất hợp lệ": len(rr),
            }
        )
    display_table(pd.DataFrame(summary), ["TB lợi suất", "Độ lệch chuẩn ngày", "Tỷ lệ phiên tăng"])
    st.subheader("Chênh lệch WTI–Brent và tương quan")
    d["spread"] = d.Brent - d.WTI
    corr = d[["WTI_return", "Brent_return"]].corr().iloc[0, 1]
    st.metric("Tương quan Pearson lợi suất ngày", f"{corr:.3f}" if pd.notna(corr) else "—")
    line(d, ["spread"], "Brent − WTI (USD/thùng)", {"spread": "Chênh lệch giá"})
    st.subheader("Tính mùa vụ theo tháng")
    # Tính từ giá cuối tháng trên toàn bộ lịch sử; loại tháng đầu/cuối của khoảng lọc nếu chưa trọn tháng.
    full = daily.set_index("price_date")[oil].resample("ME").last()
    prev = full.shift(1)
    mr = (full / prev - 1).where((full > 0) & (prev > 0))
    complete = mr.index.to_period("M").start_time >= pd.Timestamp(d.price_date.min().date()).replace(day=1)
    complete &= mr.index <= daily.price_date.max()
    complete &= mr.index <= d.price_date.max() + pd.offsets.MonthEnd(0)
    # Chỉ nhận tháng có đủ dữ liệu nguồn trong khoảng đã lọc (không tính tháng hiện tại chưa kết thúc).
    full_months = daily.groupby(daily.price_date.dt.to_period("M")).price_date.agg(["min", "max"])
    eligible = full_months.index[
        (full_months["min"] >= d.price_date.min()) & (full_months["max"] <= d.price_date.max())
    ]
    mr = mr[complete & mr.index.to_period("M").isin(eligible)].dropna()
    if len(mr):
        seasonal = (
            pd.DataFrame({"Tháng": mr.index.month, "Lợi suất": mr.to_numpy()})
            .groupby("Tháng")["Lợi suất"]
            .agg(["mean", "count"])
            .reset_index()
        )
        fig = px.bar(
            seasonal,
            x="Tháng",
            y="mean",
            hover_data=["count"],
            labels={"mean": "Lợi suất trung bình", "count": "Số tháng"},
            color="mean",
            color_continuous_scale=["#B91C1C", "#F1F5F9", "#087F8C"],
            color_continuous_midpoint=0,
        )
        fig.update_xaxes(dtick=1)
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, percent=True)
        monthly = pd.DataFrame({"Năm": mr.index.year, "Tháng": mr.index.month, "Lợi suất": mr.to_numpy()})
        heat = monthly.pivot(index="Năm", columns="Tháng", values="Lợi suất").reindex(columns=range(1, 13))
        fig = px.imshow(
            heat * 100,
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0,
            aspect="auto",
            labels={"color": "Lợi suất (%)"},
        )
        chart(fig, height=max(360, min(650, len(heat) * 25 + 90)))
        st.caption(
            "Lợi suất từ giá cuối tháng trước đến cuối tháng hiện tại; chỉ tính tháng đủ quan sát trong khoảng lọc, loại tháng cuối chưa hoàn thành. Không suy ra quan hệ nhân quả."
        )
    else:
        st.info("Chọn khoảng dài hơn để xem mùa vụ.")
    download(pd.DataFrame(summary), "thong_ke_gia.csv", "Tải thống kê giá")


elif page == "Vị thế COT":
    d = date_filter(model, "cot_range")
    valid = d.dropna(subset=["net_position_ratio"])
    a, b, c, e = st.columns(4)
    a.metric("Số tuần", len(d))
    b.metric("Tuần có COT mới", len(valid))
    c.metric("Tuần thiếu COT", len(d) - len(valid))
    e.metric("NPR mới nhất", fmt(valid.net_position_ratio.iloc[-1]) if len(valid) else "—")
    st.caption(
        "CFTC – vị thế Non-commercial, ghép theo tuần công bố; không sử dụng lại báo cáo cũ cho tuần trống."
    )
    st.subheader("Vị thế mua, bán và tổng hợp đồng mở")
    line(
        d,
        ["long", "short", "open_interest"],
        "Số hợp đồng",
        {"long": "Long", "short": "Short", "open_interest": "Open interest"},
    )
    st.subheader("Vị thế ròng và tỷ lệ vị thế ròng")
    line(d, ["net_position"], "Số hợp đồng", {"net_position": "Long − Short"})
    line(
        d,
        ["net_position_ratio", "npr_change"],
        "% / điểm phần trăm",
        {"net_position_ratio": "NPR", "npr_change": "Thay đổi NPR"},
        percent=True,
    )
    st.caption(
        "NPR = (Long − Short)/Open Interest. Thay đổi NPR tính giữa hai báo cáo hợp lệ liên tiếp được giữ trong bảng tuần."
    )
    st.subheader("Phân vị vị thế và ngưỡng cực trị")
    fig = px.line(
        d,
        x="price_date",
        y="position_percentile",
        labels={"price_date": "", "position_percentile": "Phân vị NPR"},
    )
    fig.add_hline(y=CFG.threshold, line_dash="dash", line_color="#B91C1C", annotation_text="80%")
    fig.add_hline(y=1 - CFG.threshold, line_dash="dash", line_color="#2563EB", annotation_text="20%")
    fig.update_yaxes(range=[0, 1.05])
    chart(fig, percent=True)
    st.caption("Cửa sổ 104 báo cáo COT hợp lệ; chưa đủ lịch sử hoặc thiếu COT không có tín hiệu.")
    st.subheader("Tuổi thông tin COT")
    ages = d[["price_date"]].merge(extra[["price_date", "info_age_days"]], on="price_date", how="left")
    line(ages, ["info_age_days"], "Số ngày", {"info_age_days": "Tuổi thông tin"})
    st.caption(
        "Tuổi thông tin = số ngày từ lúc ghi nhận đến tuần dùng; báo cáo dồn sau gián đoạn có thể phản ánh vị thế đã cũ."
    )
    download(
        d[
            [
                "price_date",
                "cot_date",
                "release_date",
                "long",
                "short",
                "open_interest",
                "net_position",
                "net_position_ratio",
                "npr_change",
                "position_percentile",
            ]
        ],
        "cot_features.csv",
        "Tải bảng đặc trưng COT",
    )


elif page == "Mô hình & tín hiệu":
    st.markdown(
        "Mô hình phân loại trạng thái vị thế theo phân vị NPR và hướng thay đổi NPR, sau đó kiểm tra lợi suất WTI trong 1, 2, 4 và 8 tuần tiếp theo."
    )
    st.markdown("**Tham số chuẩn:** 104 báo cáo COT · ngưỡng 80%/20% · MA 26 tuần · nắm giữ 4 tuần.")
    rules = pd.DataFrame(
        [
            ["Tích lũy mua", "> 80%", "Tăng", "—"],
            ["Tháo vị thế mua", "> 80%", "Giảm", "M1, M3; M4 nếu giá > MA26"],
            ["Tích lũy bán", "< 20%", "Giảm", "—"],
            ["Tháo vị thế bán", "< 20%", "Tăng", "M2, M3"],
            ["Trung tính", "Còn lại", "Không thỏa điều kiện", "—"],
        ],
        columns=["Trạng thái", "Phân vị NPR", "ΔNPR", "Tín hiệu mua"],
    )
    display_table(rules)
    st.caption(
        "Nếu phân vị hoặc ΔNPR bị thiếu, không phân loại và không tạo tín hiệu. Tất cả chiến lược dựa trên COT là long/cash, không bán khống."
    )
    result = period_picker("model_period")
    d = result["period"].copy()
    d["Trạng thái"] = d.regime.map(REGIME_NAMES)
    st.subheader("Trạng thái thị trường và giá WTI")
    fig = px.scatter(
        d,
        x="price_date",
        y="close",
        color="Trạng thái",
        color_discrete_map=REGIME_COLORS,
        labels={"price_date": "", "close": "USD/thùng"},
    )
    fig.add_scatter(x=d.price_date, y=d.close, mode="lines", line=dict(color="#94A3B8", width=1), name="WTI")
    chart(fig, height=415)
    counts = (
        d["Trạng thái"]
        .value_counts()
        .reindex(REGIME_NAMES.values(), fill_value=0)
        .rename_axis("Trạng thái")
        .reset_index(name="Số tuần")
    )
    chart(px.bar(counts, x="Trạng thái", y="Số tuần", color="Trạng thái", color_discrete_map=REGIME_COLORS))
    st.subheader("Lợi suất tương lai theo trạng thái")
    h = st.radio(
        "Kỳ hạn phân tích chi tiết", [1, 2, 4, 8], horizontal=True, index=2, format_func=lambda x: f"{x} tuần"
    )
    summary = result["regimes"].copy()
    summary["Trạng thái"] = summary.regime.map(REGIME_NAMES)
    summary["Kỳ hạn"] = summary.horizon.astype(str) + " tuần"
    chart(
        px.bar(
            summary,
            x="Trạng thái",
            y="mean_return",
            color="Kỳ hạn",
            barmode="group",
            hover_data=["count"],
            labels={"mean_return": "Lợi suất tương lai TB", "count": "Số quan sát"},
        ),
        True,
    )
    subset = summary.loc[summary.horizon.eq(h)]
    left, right = st.columns(2)
    with left:
        st.markdown("**Tỷ lệ lợi suất dương**")
        chart(
            px.bar(
                subset,
                x="Trạng thái",
                y="hit_rate",
                color="Trạng thái",
                color_discrete_map=REGIME_COLORS,
                hover_data=["count"],
                labels={"hit_rate": "Tỷ lệ tăng"},
            ),
            True,
        )
    with right:
        st.markdown("**Phân phối lợi suất**")
        chart(
            px.box(
                d[d.regime.isin(REGIMES)],
                x="Trạng thái",
                y=f"forward_return_{h}w",
                color="Trạng thái",
                color_discrete_map=REGIME_COLORS,
                labels={f"forward_return_{h}w": "Lợi suất"},
            ),
            True,
        )
    display_table(
        summary[["Trạng thái", "horizon", "count", "mean_return", "median_return", "hit_rate", "std_return"]],
        ["mean_return", "median_return", "hit_rate", "std_return"],
        {
            "horizon": "Số tuần",
            "count": "Số quan sát",
            "mean_return": "LN trung bình",
            "median_return": "LN trung vị",
            "hit_rate": "Tỷ lệ tăng",
            "std_return": "Độ lệch chuẩn",
        },
    )
    st.caption(
        "Forward return chỉ là nhãn đánh giá lịch sử, không đưa vào tạo tín hiệu; không tính giá sau ngày cuối kỳ. Lợi suất chồng lấn có thể phụ thuộc nhau; số quan sát nhỏ không chứng minh khả năng dự báo."
    )
    download(summary, "regime_forward_returns.csv", "Tải kết quả mô hình")


elif page == "Backtesting":
    result = backtest_period_picker()
    d = result["period"]
    st.caption(
        f"Khoảng thực tế: {date_fmt(d.price_date.min())} – {date_fmt(d.price_date.max())}. Tín hiệu tuần t, mua đóng cửa t+1, giữ 4 tuần, phí 10 bps mỗi chiều. Vốn ban đầu 1; không chồng lấn lệnh, không đòn bẩy."
    )
    metrics = result["metrics"].set_index("strategy")
    diagnostic = strategy_diagnostics(result, CFG)
    st.subheader("Kết quả 5 chiến lược")
    for col, strategy in zip(st.columns(5), LABELS):
        row = metrics.loc[strategy]
        col.metric(strategy + " · Lợi suất", fmt(row.cumulative_return))
        if strategy == "M0":
            col.caption("Mua và giữ")
        elif row.trades == 0:
            col.caption("Không phát sinh giao dịch")
        else:
            col.caption(f"{int(row.trades)} lệnh · thắng {fmt(row.win_rate)}")
    st.markdown(
        "M0: Buy & Hold · M1: Bullish Unwind · M2: Bearish Unwind · M3: Any Unwind · M4: Bullish Unwind + giá trên MA26."
    )
    curves = result["curves"].copy()
    curves["drawdown"] = curves.equity / curves.groupby("strategy").equity.cummax().clip(lower=1) - 1
    curves["return"] = curves.equity - 1
    selected = st.multiselect(
        "Chiến lược trên biểu đồ",
        list(LABELS),
        default=list(LABELS),
        format_func=lambda s: s + " – " + LABELS[s],
    )
    if selected:
        show = curves[curves.strategy.isin(selected)]
        measure = st.radio("Hiển thị đường hiệu suất", ["Vốn tích lũy", "Lợi suất tích lũy"], horizontal=True)
        y = "equity" if measure == "Vốn tích lũy" else "return"
        chart(
            px.line(
                show,
                x="price_date",
                y=y,
                color="strategy",
                color_discrete_map=COLORS,
                labels={"price_date": "", y: measure, "strategy": "Chiến lược"},
            ),
            y == "return",
            425,
        )
        chart(
            px.line(
                show,
                x="price_date",
                y="drawdown",
                color="strategy",
                color_discrete_map=COLORS,
                labels={"price_date": "", "drawdown": "Drawdown", "strategy": "Chiến lược"},
            ),
            True,
        )
    else:
        st.info("Chọn ít nhất một chiến lược để xem đường vốn và drawdown.")
    st.subheader("Chỉ tiêu đánh giá")
    metric_table(result["metrics"], diagnostic)
    st.caption(
        "Không xác định: chỉ tiêu không tính được từ kỳ dữ liệu, ví dụ tỷ lệ thắng khi không có lệnh hoặc Sharpe khi độ lệch chuẩn lợi suất bằng 0. Không áp dụng: chỉ tiêu theo từng lệnh đối với M0."
    )
    st.subheader("Kiểm định: lợi suất có đáng tin không?")
    display_table(
        trade_significance(result["trades"]),
        percentages=("cumulative_return", "return_without_best_trade", "best_trade", "mean_return"),
        names={
            "strategy": "Chiến lược",
            "trades": "Số lệnh",
            "cumulative_return": "LN tích lũy",
            "return_without_best_trade": "LN khi bỏ lệnh tốt nhất",
            "best_trade": "Lệnh tốt nhất",
            "mean_return": "LN TB/lệnh",
            "t_stat": "t",
            "p_value": "p",
            "note": "Kết luận",
        },
    )
    st.caption(
        "Nếu lợi suất biến mất khi bỏ lệnh tốt nhất, kết quả phụ thuộc vào một lệnh. t-test chỉ chạy khi có từ 5 lệnh; p < 0,05 mới coi là có ý nghĩa thống kê."
    )
    st.subheader("Nhận xét theo dữ liệu")
    for note in backtest_commentary(result, CFG):
        st.markdown("- " + note)
    with st.expander("Giải thích chỉ tiêu"):
        st.markdown(
            """- Lợi suất tích lũy: vốn cuối kỳ / vốn ban đầu − 1. CAGR: tăng trưởng năm hóa.
- Max drawdown: mức giảm lớn nhất so với đỉnh vốn.
- Sharpe: lợi suất vượt phi rủi ro trên độ lệch chuẩn, năm hóa từ lợi suất tuần (lãi phi rủi ro = 0).
- Tỷ lệ thắng: số lệnh có lợi nhuận ròng dương / tổng số lệnh. Tỷ lệ nắm giữ: số tuần có vị thế / tổng số tuần đánh giá.
- M0 là chuẩn mua và giữ. Với chiến lược đứng ngoài, lợi suất và drawdown bằng 0 nhưng không có tỷ lệ thắng hay Sharpe xác định."""
        )
    st.subheader("Tín hiệu và lịch sử giao dịch")
    display_table(
        diagnostic,
        names={
            "strategy": "Chiến lược",
            "signals": "Tín hiệu",
            "trades": "Lệnh hoàn tất",
            "status": "Trạng thái",
            "reason": "Giải thích",
        },
    )
    scope = st.selectbox(
        "Chiến lược xem chi tiết",
        ["Tất cả", *COT_STRATEGIES],
        format_func=lambda x: "Tất cả M1–M4" if x == "Tất cả" else x + " – " + LABELS[x],
        key="backtest_detail",
    )
    if scope == "Tất cả":
        trades = result["trades"].copy()
        fig = go.Figure()
        fig.add_bar(
            x=diagnostic.strategy,
            y=diagnostic.signals,
            name="Số tín hiệu",
            marker_color="#94A3B8",
            text=diagnostic.signals,
        )
        fig.add_bar(
            x=diagnostic.strategy,
            y=diagnostic.trades,
            name="Lệnh hoàn tất",
            marker_color="#087F8C",
            text=diagnostic.trades,
        )
        fig.update_layout(barmode="group", yaxis_title="Số lần")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_yaxes(range=[0, max(1, float(diagnostic.signals.max()) * 1.15)])
        chart(fig)
    else:
        trades = result["trades"].loc[result["trades"].strategy.eq(scope)].copy()
        sig = d[d[scope]]
        fig = go.Figure()
        fig.add_scatter(x=d.price_date, y=d.close, name="WTI", mode="lines", line=dict(color=COLORS["WTI"]))
        fig.add_scatter(
            x=d.price_date, y=d.ma, name="MA26", mode="lines", line=dict(color="#64748B", dash="dot")
        )
        fig.add_scatter(
            x=sig.price_date,
            y=sig.close,
            name="Tín hiệu",
            mode="markers",
            marker=dict(color="#EAB308", size=8, symbol="circle"),
        )
        fig.add_scatter(
            x=trades.entry_date,
            y=trades.entry_price,
            name="Vào lệnh",
            mode="markers",
            marker=dict(color="#15803D", size=12, symbol="triangle-up"),
        )
        fig.add_scatter(
            x=trades.exit_date,
            y=trades.exit_price,
            name="Thoát lệnh",
            mode="markers",
            marker=dict(color="#B91C1C", size=12, symbol="triangle-down"),
        )
        fig.update_yaxes(title="USD/thùng")
        chart(fig, height=420)
        detail = diagnostic.set_index("strategy").loc[scope]
        st.caption(f"{len(sig)} tín hiệu, {len(trades)} lệnh hoàn tất. {detail.reason}")
    if trades.empty:
        st.info("Không phát sinh giao dịch hoàn tất trong phạm vi đang xem.")
    else:
        display_table(
            trades,
            ["gross_return", "net_return"],
            {
                "strategy": "Chiến lược",
                "signal_date": "Ngày tín hiệu",
                "entry_date": "Ngày mua",
                "exit_date": "Ngày bán",
                "entry_price": "Giá mua",
                "exit_price": "Giá bán",
                "gross_return": "LN trước phí",
                "net_return": "LN sau phí",
                "holding_weeks": "Số tuần giữ",
            },
        )
    a, b = st.columns(2)
    with a:
        download(
            result["metrics"].merge(diagnostic.drop(columns="trades"), on="strategy", how="left"),
            "backtest_metrics.csv",
            "Tải chỉ tiêu và giải thích",
        )
    with b:
        download(result["trades"], "backtest_trades.csv", "Tải toàn bộ lịch sử lệnh")
    st.caption(
        "Backtesting là kiểm định lịch sử trên giá đã cung cấp; chưa mô hình hóa roll hợp đồng, ký quỹ, trượt giá và thanh khoản."
    )


elif page == "Độ nhạy":
    st.markdown(
        "So sánh mức độ thay đổi kết quả giữa các cấu hình tham số cho M1–M4. M0 không phụ thuộc cửa sổ COT, ngưỡng phân vị hay kỳ giữ lệnh nên không đưa vào độ nhạy."
    )
    split_label = st.radio(
        "Giai đoạn phân tích",
        ["Xác thực · 2021–2022", "Phát triển · đến 2020"],
        horizontal=True,
        key="sensitivity_split",
    )
    split = "validation" if split_label.startswith("Xác thực") else "development"
    if split == "development":
        st.caption(
            "Giai đoạn phát triển: minh họa ảnh hưởng tham số trên dữ liệu lịch sử trong mẫu; không phải kết quả xác thực ngoài mẫu."
        )
    else:
        st.caption(
            "Giai đoạn xác thực: đánh giá độ nhạy sau kỳ phát triển; không sử dụng dữ liệu kiểm định 2023–2025 để thay đổi cấu hình chuẩn."
        )
    scope = st.selectbox(
        "Chiến lược phân tích",
        ["Tất cả", *COT_STRATEGIES],
        format_func=lambda x: "Tất cả M1–M4" if x == "Tất cả" else x + " – " + LABELS[x],
        key="sensitivity_scope",
    )
    st.caption(
        "12 cấu hình/chiến lược = 52/104 báo cáo × ngưỡng 80/85% × giữ 2/4/8 tuần. Giữ nguyên MA26 cho M4, phí 10 bps mỗi chiều và warm-up chung 104 báo cáo."
    )
    with st.spinner("Đang đánh giá các cấu hình..."):
        full_s = cached_sensitivity(df, split).copy()
    s = full_s if scope == "Tất cả" else full_s.loc[full_s.strategy.eq(scope)].copy()
    st.caption(f"Khoảng thực tế: {date_fmt(s.period_start.iloc[0])} – {date_fmt(s.period_end.iloc[0])}.")
    stats = sensitivity_summary(s)
    a, b, c, e = st.columns(4)
    a.metric("Lượt cấu hình", stats["n"])
    b.metric("Có giao dịch", stats["active"])
    c.metric("Không phát sinh giao dịch", stats["no_trade"])
    e.metric(
        "Có lãi (trong số có lệnh)",
        f'{stats["positive"]}/{stats["active"]}' if stats["active"] else NOT_DEFINED,
    )
    st.subheader("Số lệnh theo cấu hình")
    sensitivity_heatmap(s, "trades", scope == "Tất cả")
    st.subheader("So sánh chỉ tiêu theo cấu hình")
    metric = st.selectbox(
        "Chỉ tiêu xem trên bản đồ nhiệt",
        ["cumulative_return", "max_drawdown", "sharpe", "win_rate"],
        format_func=lambda m: METRIC_NAMES[m],
        key="sensitivity_metric",
    )
    sensitivity_heatmap(s, metric, scope == "Tất cả")
    st.subheader("Nhận xét theo dữ liệu")
    for strategy, group in s.groupby("strategy", sort=False):
        v = sensitivity_summary(group)
        if not v["active"]:
            reason = (
                group.reason.iloc[0]
                if group.reason.nunique() == 1
                else "Không có lệnh hoàn tất ở bất kỳ cấu hình nào; xem lý do theo từng cấu hình trong bảng."
            )
            st.markdown(
                f"- **{strategy}:** 0/12 cấu hình có lệnh. {reason} Không thể kết luận độ ổn định của lợi nhuận chỉ từ các giá trị bằng 0."
            )
        else:
            st.markdown(
                f"- **{strategy}:** {v['active']}/12 cấu hình có lệnh, {v['positive']} cấu hình có lợi suất dương; lợi suất các cấu hình có lệnh từ {fmt(v['min_return'])} đến {fmt(v['max_return'])}. Số lệnh từ {v['min_trades']} đến {v['max_trades']}."
            )
    st.caption(
        "Các khoảng lợi suất chỉ tính cấu hình có lệnh. Khác biệt kết quả là mô tả ảnh hưởng tham số, không phải bằng chứng chọn được chiến lược tối ưu."
    )
    st.subheader("Bảng kết quả chi tiết")
    fields = [
        "strategy",
        "window",
        "threshold",
        "hold",
        "signals",
        "trades",
        "status",
        "win_rate",
        "cumulative_return",
        "max_drawdown",
        "sharpe",
        "reason",
    ]
    table = s[fields].copy()
    for col in ["threshold", *PERCENT_COLS]:
        if col in table:
            table[col] = table[col].map(fmt)
    table["sharpe"] = table.sharpe.map(lambda x: NOT_DEFINED if pd.isna(x) else f"{x:.2f}")
    table["trades"] = table.trades.astype(int)
    display_table(
        table,
        names={
            **METRIC_NAMES,
            "window": "Cửa sổ",
            "threshold": "Ngưỡng trên",
            "hold": "Giữ (tuần)",
            "signals": "Số tín hiệu",
            "status": "Trạng thái",
            "reason": "Giải thích",
        },
    )
    download(s, f"{split}_sensitivity_{'all' if scope == 'Tất cả' else scope}.csv", "Tải kết quả đang xem")
    st.caption(
        "Mô hình chuẩn vẫn giữ cấu hình theo tài liệu tham khảo; không sử dụng tập kiểm định hoặc tập bổ sung để chọn tham số."
    )


else:
    st.subheader("Nguồn, phạm vi và công cụ")
    display_table(
        pd.DataFrame(
            [
                [
                    "Yahoo Finance – CL=F / BZ=F",
                    f"{date_fmt(daily.price_date.min())} – {date_fmt(daily.price_date.max())}",
                    len(daily),
                    "price_daily_clean.csv",
                ],
                [
                    "CFTC – COT WTI Non-commercial",
                    f"{date_fmt(cot.cot_date.min())} – {date_fmt(cot.cot_date.max())}",
                    len(cot),
                    "cot_clean.csv",
                ],
                [
                    "Bảng tuần đã ghép",
                    f"{date_fmt(df.price_date.min())} – {date_fmt(df.price_date.max())}",
                    len(df),
                    "weekly_dataset.csv",
                ],
            ],
            columns=["Nguồn dữ liệu", "Khoảng dữ liệu", "Số dòng", "Tệp"],
        )
    )
    st.markdown(
        "Dữ liệu lưu CSV cục bộ, chạy offline sau khi cài thư viện. Python, pandas, NumPy xử lý số liệu; Plotly và Streamlit trực quan hóa; VS Code phát triển và chạy mã."
    )
    st.subheader("Tiền xử lý và kiểm toán ngày công bố")
    st.markdown(
        """1. Làm sạch ngày và giá, đồng bộ WTI/Brent theo phiên; giữ giá âm WTI trong chuỗi giá, loại lợi suất phần trăm không hợp lệ.
2. Tổng hợp giá đóng cửa cuối tuần (nhãn thứ Sáu); loại tuần cuối chưa hoàn chỉnh.
3. Ghép COT theo **release_date**, giữ báo cáo mới nhất nếu trùng tuần công bố; không điền COT vào tuần trống.
4. Tạo đặc trưng từ lịch sử, phân loại trạng thái; chia các kỳ theo thời gian và thực thi tín hiệu trễ một tuần."""
    )
    basis = cot.release_basis.value_counts()
    official = int(basis.get("official", 0))
    scheduled = int(basis.get("bounded", 0) + basis.get("modeled", 0))
    a, b, c, e = st.columns(4)
    a.metric("COT ngày chính thức", official)
    b.metric("Chặn trên / mô phỏng", scheduled)
    c.metric("Ngày ước lượng theo quy tắc", int(basis.get("estimated", 0)))
    e.metric("Tuần thiếu COT", int(df.cot_date.isna().sum()))
    st.caption(
        "Không phải toàn bộ ngày công bố đã được xác minh: các ngày ước lượng và mô phỏng vẫn có thể sai. Chặn trên = CFTC chỉ nêu tuần; mô phỏng = CFTC chỉ nêu nhịp công bố."
    )
    st.subheader("Dữ liệu và khả năng tái lập")
    choice = st.selectbox(
        "Xem bảng dữ liệu",
        [
            "Giá ngày",
            "COT gốc đã làm sạch",
            "Dữ liệu ghép tuần",
            "Đặc trưng và tín hiệu",
            "Kiểm toán ngày công bố",
        ],
    )
    tables = {
        "Giá ngày": (daily[["price_date", "WTI", "Brent"]], "price_daily_view.csv"),
        "COT gốc đã làm sạch": (cot, "cot_clean.csv"),
        "Dữ liệu ghép tuần": (df, "weekly_dataset.csv"),
        "Đặc trưng và tín hiệu": (model, "model_features.csv"),
    }
    if choice == "Kiểm toán ngày công bố":
        audit_path = DATA / "release_audit.csv"
        tables[choice] = (
            pd.read_csv(audit_path) if audit_path.exists() else extra,
            "cot_release_audit_view.csv",
        )
    table, filename = tables[choice]
    st.caption(f"{len(table):,} dòng · xem toàn bộ bằng thanh cuộn hoặc tải CSV")
    st.dataframe(table, width="stretch", hide_index=True, height=340)
    download(table, filename)
    st.subheader("Tài liệu tham khảo")
    st.markdown(
        """- [Python-based Oil & Gas Price Analysis – Medium](https://medium.com/@sametgirgin/python-based-oil-gas-price-analysis-1fe5e10a23b0)
- [Build a Positioning-Based Crude Oil Strategy in Python – freeCodeCamp](https://www.freecodecamp.org/news/build-a-positioning-based-crude-oil-strategy-in-python/)
- [CFTC – Commitments of Traders](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm)
- [Yahoo Finance – WTI](https://finance.yahoo.com/quote/CL%3DF/) · [Brent](https://finance.yahoo.com/quote/BZ%3DF/)"""
    )
