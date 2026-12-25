# Phân tích giá dầu thô WTI/Brent và vị thế COT

Tiểu luận môn *Phân tích dữ liệu tài chính quy mô lớn*, chuyên đề 4. Một pipeline duy nhất: **dữ liệu -> EDA -> chế độ thị trường COT -> backtest -> kiểm định -> dashboard**.
Đây là phân tích lịch sử, không phải khuyến nghị đầu tư.

## Chạy (Windows / PowerShell, Python 3.10-3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py              # chạy toàn bộ, dùng dữ liệu có sẵn (không cần Internet)
.\.venv\Scripts\python.exe -m pytest -q            # 42 bài kiểm thử
.\.venv\Scripts\python.exe -m streamlit run app.py # dashboard, mở http://localhost:8501
```
Mặc định chương trình đọc dữ liệu đã lưu (`data/raw/price_cache.csv`, `cot_raw.csv`, giá đến 18/12/2026) nên mỗi lần chạy cho cùng một kết quả. Tải dữ liệu mới từ CFTC và Yahoo Finance (miễn phí, không cần API key): `run_all.py --refresh`; khi đó số liệu có thể khác báo cáo.

## Cấu trúc

```
run_all.py            một lệnh chạy cả pipeline        app.py   dashboard Streamlit (7 trang)
config.py             đường dẫn + tham số (104 báo cáo, ngưỡng 80%, MA26, giữ 4 tuần, phí 10 bps)
data/raw/             cot_raw.csv, price_cache.csv      (dữ liệu tải về)
data/reference/       cftc_release_overrides.csv        (ngày công bố ngoại lệ theo thông báo CFTC)
data/processed/       price_daily_clean, cot_clean, weekly_dataset, weekly_extended, release_audit
src/data/             fetch_cot -> release_dates -> build_dataset (+ data_loader: kiểm tra hợp đồng dữ liệu)
src/eda/              price_eda (Hình 3.1-3.5), cot_eda (3.6-3.10), extra_stats, weekly_stats
src/model/            features, regime_model, strategy, backtest, metrics, pipeline, sensitivity,
                      significance (kiểm định), analysis_summary, visualization, run_model
outputs/eda/          hình + bảng mô tả               outputs/model/   kết quả mô hình, backtest, kiểm định
tests/                42 bài kiểm thử
```

## Quy trình và quyết định kỹ thuật chính

1. **Giá âm WTI 20/04/2020 (-37,63):** giữ trong file giá ngày (có cờ `wti_price_valid`), loại khỏi lợi suất, cực trị, MA, biến động (nếu không, lợi suất ngày kế tiếp sai thành -127%).
2. **Look-ahead bias:** COT ghi nhận thứ Ba nhưng công bố sau đó. Mỗi báo cáo được gán vào **tuần công bố** (`release_date`), tuần không có báo cáo mới để trống 5 cột COT, tín hiệu thực thi ở giá đóng cửa tuần kế tiếp.
3. **Ngày công bố:** lấy từ thông báo ngoại lệ của CFTC (shutdown 2013, 2018-19, 2025; sự cố ION 2023; quốc tang 01/2025; các ngày lễ), còn lại ước lượng theo quy tắc. Cột `release_basis`:
   `official` 29 (CFTC nêu đúng ngày) · `bounded` 4 (chỉ nêu tuần, lấy thứ Sáu của tuần) · `modeled` 9 (mô phỏng hàng đợi, thận trọng) · `estimated` 843 (quy tắc). `release_audit.csv` so sánh với quy tắc cũ: 36 báo cáo trễ hơn, tối đa 47 ngày. Ví dụ: tuần 31/10 và 07/11/2025 trước đây có tín hiệu `bearish_unwind` từ dữ liệu chưa công bố, nay không có COT.
4. **Tuần chỉ giữ một báo cáo (báo cáo mới nhất):** 58 báo cáo cùng tuần công bố bị gộp (vẫn còn trong `cot_clean.csv`), nên cửa sổ 104 là 104 *báo cáo được giữ*, không phải 104 tuần lịch.
5. **Kiểm định đơn giản (`src/model/significance.py`):** (a) lợi suất khi **bỏ lệnh lãi nhất**, (b) t-test một mẫu (chỉ khi có ≥ 5 lệnh). Kỳ test 2023-2025: M2 lãi +22,7% nhưng bỏ lệnh tốt nhất còn -0,6%, t = 0,77, p = 0,46. Toàn kỳ: không chiến lược nào có ý nghĩa thống kê (p từ 0,66 đến 0,81 với M2, M3; 0,68-0,69 với M1, M4).

## Hạn chế cần nêu khi báo cáo

- Ngày công bố 2013 và 2019 là mô phỏng (CFTC không nêu đủ ngày); các ngày `estimated` chưa được xác minh từng ngày.
- Báo cáo bù sau gián đoạn có tuổi thông tin lớn (tới 45 ngày, cột `info_age_days` trong `weekly_extended.csv`); mô hình vẫn dùng theo đặc tả gốc.
- Tham số (cửa sổ 104, ngưỡng 0,8, MA 26, giữ 4 tuần) cố định từ trước, tham khảo bài mẫu và không tối ưu trên kỳ test 2023-2025. Kỳ test nằm trong khoảng dữ liệu của bài mẫu nên không phải kiểm định độc lập hoàn toàn. Giai đoạn 2026 (từ 01/01) rất ngắn, chỉ để tham khảo; toàn kỳ 2012-nay có nhiều lệnh nhất (M2: 33 lệnh) nên dùng để xét ý nghĩa thống kê.
- Kết quả không ổn định giữa các kỳ (M1 thắng ở kỳ phát triển, M2 thắng ở kỳ test); mẫu lệnh ít. Giá là chuỗi futures gần hạn nối liền, chưa mô hình hóa roll, ký quỹ, trượt giá.

## Tài liệu tham khảo

- Adithyan (2026), *How to Build a Positioning-Based Crude Oil Strategy in Python*, freeCodeCamp.
- Girgin (2019), *Python-based Oil & Gas Price Analysis*, Medium.
- CFTC, Commitments of Traders và Historical Special Announcements: https://www.cftc.gov/MarketReports/CommitmentsofTraders/
