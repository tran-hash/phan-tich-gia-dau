"""
Chạy TOÀN BỘ pipeline theo đúng thứ tự bằng một lệnh:

    python run_all.py              # dùng dữ liệu đã có trong data/raw (không cần Internet)
    python run_all.py --refresh    # tải lại COT (CFTC) và giá (Yahoo Finance) rồi chạy

Mặc định đọc data/raw/price_cache.csv và cot_raw.csv nên mỗi lần chạy cho cùng một kết quả.
Sau khi xong, xem dashboard:  streamlit run app.py
"""

import subprocess
import sys

STEPS = [
    ("Làm sạch giá và EDA giá dầu (Hình 3.1-3.5)", "src.eda.price_eda"),
    ("Ghép giá + COT theo ngày công bố -> bảng tuần", "src.data.build_dataset"),
    ("EDA vị thế COT (Hình 3.6-3.10)", "src.eda.cot_eda"),
    ("Phân tích bổ sung (so với phân phối chuẩn, kiểm định nhị thức)", "src.eda.extra_stats"),
    ("Chế độ thị trường, backtest, độ nhạy, kiểm định", "src.model.run_model"),
]
REFRESH = "--refresh" in sys.argv
if REFRESH:
    STEPS.insert(0, ("Tải COT từ CFTC", "src.data.fetch_cot"))

for number, (name, module) in enumerate(STEPS, 1):
    print(f"\n===== [{number}/{len(STEPS)}] {name} =====", flush=True)
    args = ["--refresh"] if REFRESH and module == "src.eda.price_eda" else []
    code = subprocess.call([sys.executable, "-m", module, *args])
    if code != 0:
        sys.exit(f"Dừng: {module} lỗi (mã {code}). Xem thông báo ở trên.")
print("\nXONG. Kết quả: outputs/eda/ (hình, bảng mô tả) và outputs/model/ (mô hình, backtest, kiểm định).")
