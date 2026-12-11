# Xuất bảng dữ liệu cho Power BI.
# Chạy: python src/04_export_powerbi.py  (cần chạy 01_eda.py và 02_models.py trước)
# Kết quả: data/powerbi/don_hang.csv, data/powerbi/kich_ban_cam_ket.csv (nguồn của powerbi/delivery_performance.pbip)
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]   # thư mục gốc repo
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "data" / "powerbi"

orders = pd.read_parquet(PROCESSED / "orders.parquet").reset_index()
pred = pd.read_csv(PROCESSED / "predictions.csv", encoding="utf-8-sig",
                   usecols=["Order Id", "split", "late_proba", "threshold", "late_pred"])
df = orders.merge(pred, on="Order Id", how="left")      # đơn hủy không có dự báo -> trống
assert len(df) == len(orders)

MODE_ORDER = {"Same Day": 1, "First Class": 2, "Second Class": 3, "Standard Class": 4}
STATUS_VI = {"Late delivery": "Giao trễ", "Advance shipping": "Giao sớm",
             "Shipping on time": "Giao đúng hạn", "Shipping canceled": "Hủy"}
WEEKDAY_VI = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]

d = df["order_date"]
has_pred = df["late_pred"].notna()
ket_qua = np.select([df["late"].eq(df["late_pred"]), df["late"].eq(1)], ["Đúng", "Bỏ sót"], "Báo nhầm")

out = pd.DataFrame({
    "Mã đơn": df["Order Id"],
    "Ngày đặt": d,
    "Tháng đặt": d.dt.to_period("M").dt.to_timestamp(),
    "Giờ đặt": d.dt.hour,
    "Buổi đặt": np.where(d.dt.hour >= 12, "Từ 12h", "Trước 12h"),
    "Thứ": [WEEKDAY_VI[i] for i in d.dt.dayofweek],
    "Thứ (số)": d.dt.dayofweek + 1,                         # để sort cột Thứ
    "Cuối tuần": np.where(d.dt.dayofweek >= 5, "Cuối tuần", "Ngày thường"),
    "Phương thức giao": df["mode"],
    "Thứ tự phương thức": df["mode"].map(MODE_ORDER),        # để sort cột Phương thức giao
    "Tình trạng giao": df["status"].map(STATUS_VI),
    "Trễ": df["late"],
    "Đúng hẹn": df["on_time"].astype(int),
    "Hủy": df["canceled"].astype(int),
    "Ngày cam kết": df["days_sched"],
    "Ngày thực tế": df["days_real"],
    "Độ trễ (ngày)": df["delay"],
    "Thị trường": df["Market"],
    "Khu vực": df["Order Region"],
    "Quốc gia": df["Order Country"],
    "Nhóm khách hàng": df["Customer Segment"],
    "Hình thức thanh toán": df["Type"],
    "Số dòng sản phẩm": df["items"],
    "Giá trị đơn": df["sales"].round(2),
    "Tập dữ liệu": df["split"],
    "Xác suất trễ": df["late_proba"],
    "Ngưỡng": df["threshold"],
    "Dự báo trễ": df["late_pred"].astype("Int64"),
    "Kết quả dự báo": pd.Series(ket_qua, index=df.index).where(has_pred),
})
out.to_csv(OUT / "don_hang.csv", index=False, encoding="utf-8-sig")

# Kịch bản sửa cam kết: tỷ lệ trễ nếu đổi số ngày cam kết (tính trên số ngày giao thực tế)
ship = df[~df["canceled"]]
pm = ship["order_date"].dt.hour >= 12


def late_rate(fc, sd_pm, sc, st):
    commit = ship["mode"].map({"First Class": fc, "Second Class": sc, "Standard Class": st, "Same Day": 0})
    commit = commit.where(~(ship["mode"].eq("Same Day") & pm), sd_pm)
    return (ship["days_real"] > commit).mean()


scen = pd.DataFrame([
    (1, "Hiện tại", late_rate(1, 0, 2, 4)),
    (2, "First Class 2 ngày, Same Day sau 12h 1 ngày", late_rate(2, 1, 2, 4)),
    (3, "+ Second Class 4 ngày", late_rate(2, 1, 4, 4)),
    (4, "+ Standard Class 5 ngày", late_rate(2, 1, 4, 5)),
    (5, "Second & Standard 6 ngày", late_rate(2, 1, 6, 6)),
], columns=["Thứ tự", "Kịch bản", "Tỷ lệ trễ kịch bản"])   # khác tên measure [Tỷ lệ trễ]
scen.to_csv(OUT / "kich_ban_cam_ket.csv", index=False, encoding="utf-8-sig")

# Tự kiểm tra: khớp số liệu đã báo cáo
assert out["Hủy"].sum() == 2855 and len(out) == 65752
assert abs(out.loc[out["Hủy"].eq(0), "Trễ"].mean() - 0.573) < 0.001
assert out.loc[has_pred.to_numpy(), "Kết quả dự báo"].notna().all()
print(f"don_hang.csv: {len(out):,} dòng | kich_ban_cam_ket.csv: {len(scen)} dòng -> {OUT}")
