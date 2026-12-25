"""Tham số mặc định theo freeCodeCamp; không tối ưu trên tập test."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Dữ liệu: raw (tải về) -> reference (thông báo CFTC) -> processed (đã làm sạch, đầu vào của mô hình)
DATA_RAW = ROOT / "data" / "raw"
DATA_REFERENCE = ROOT / "data" / "reference"
DATA = ROOT / "data" / "processed"
# Kết quả: eda/ (hình + bảng mô tả) và model/ (chế độ thị trường, backtest, kiểm định)
OUTPUT_EDA = ROOT / "outputs" / "eda"
OUTPUT_MODEL = ROOT / "outputs" / "model"
REGIMES = ["bullish_buildup", "bullish_unwind", "bearish_buildup", "bearish_unwind", "neutral"]
LABELS = {
    "M0": "Buy & Hold",
    "M1": "Bullish Unwind",
    "M2": "Bearish Unwind",
    "M3": "Any Unwind",
    "M4": "Bullish Unwind + MA",
}
PERIODS = {
    "development": ("2012-01-06", "2020-12-31"),
    "validation": ("2021-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2025-12-31"),
}


@dataclass(frozen=True)
class Config:
    window: int = 104
    threshold: float = 0.80
    ma: int = 26
    hold: int = 4
    cost_bps: float = 10.0  # mỗi chiều, không phải chi phí thị trường thực tế
    risk_free: float = 0.0

    def __post_init__(self):
        if (
            self.window < 2
            or self.ma < 2
            or self.hold < 1
            or not 0.5 < self.threshold < 1
            or not 0 <= self.cost_bps < 10000
            or self.risk_free <= -1
        ):
            raise ValueError("Tham số không hợp lệ.")
