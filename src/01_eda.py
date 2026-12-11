# %% [markdown]
# # EDA – Hiệu suất giao hàng (DataCo Supply Chain)
# Câu hỏi: giao hàng đúng hẹn tới đâu, trễ bao nhiêu, trễ ở đâu và vì sao.
#
# Đơn vị phân tích = ĐƠN HÀNG (Order Id). Thông tin giao hàng (mode, status, số ngày, market)
# giống nhau cho mọi item trong 1 đơn, nên tính theo item sẽ đếm trùng các đơn nhiều item.
#
# KPI:
# - Tỷ lệ đúng hẹn (OTD) = (Shipping on time + Advance shipping) / đơn không hủy
# - Tỷ lệ trễ            = Late delivery / đơn không hủy
# - Độ trễ (delay)       = số ngày thực tế - số ngày cam kết (>0 là trễ)
# - Tỷ lệ hủy            = Shipping canceled / tổng đơn (= Order Status CANCELED + SUSPECTED_FRAUD)
#
# Chạy cả file: `python eda.py` -> biểu đồ lưu vào eda_out/. Chạy từng cell trong VS Code cần ipykernel.

# %% Setup
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"e:\phân tích hiệu suất giao hàng")
DATA = ROOT / "DataCoSupplyChainDataset.csv" / "DataCoSupplyChainDataset.csv"
OUT = ROOT / "eda_out"
OUT.mkdir(exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
MODE_ORDER = ["Same Day", "First Class", "Second Class", "Standard Class"]


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=110)
    plt.close()


# %% 1. Load + làm sạch
raw = pd.read_csv(DATA, encoding="latin-1")
df = raw.rename(columns={
    "order date (DateOrders)": "order_date",
    "shipping date (DateOrders)": "ship_date",
    "Days for shipping (real)": "days_real",
    "Days for shipment (scheduled)": "days_sched",
    "Delivery Status": "status",
    "Late_delivery_risk": "late",
    "Shipping Mode": "mode",
})
df["order_date"] = pd.to_datetime(df["order_date"], format="%m/%d/%Y %H:%M")
df["ship_date"] = pd.to_datetime(df["ship_date"], format="%m/%d/%Y %H:%M")
assert df["late"].eq(df["status"].eq("Late delivery")).all()

# %% 2. Bảng cấp đơn hàng
ORDER_COLS = ["status", "late", "mode", "days_real", "days_sched", "Market", "Order Region",
              "Order Country", "Customer Segment", "Type", "order_date"]
assert df.groupby("Order Id")[ORDER_COLS].nunique().max().max() == 1, "thông tin giao hàng khác nhau trong 1 đơn"

orders = df.groupby("Order Id").agg(
    **{c: (c, "first") for c in ORDER_COLS},
    items=("Order Item Id", "size"),
    sales=("Sales", "sum"),
)
orders["canceled"] = orders["status"].eq("Shipping canceled")
orders["on_time"] = orders["status"].isin(["Shipping on time", "Advance shipping"])
orders["delay"] = orders["days_real"] - orders["days_sched"]
orders["month"] = orders["order_date"].dt.to_period("M")
ship = orders[~orders["canceled"]]          # mẫu số KPI giao hàng
print(f"{len(orders):,} đơn | {ship.shape[0]:,} đơn không hủy")


def kpi(g):
    """Bảng KPI giao hàng cho 1 nhóm đơn không hủy."""
    late = g[g["late"] == 1]
    return pd.Series({
        "orders": len(g),
        "otd_rate": g["on_time"].mean(),
        "late_rate": g["late"].mean(),
        "sched_days": g["days_sched"].mean(),
        "real_days": g["days_real"].mean(),
        "avg_delay_if_late": late["delay"].mean(),
        "late_2d+_rate": (g["delay"] >= 2).mean(),
    })


# %% 3. Scorecard tổng
print(kpi(ship).round(3))
print(f"Tỷ lệ hủy: {orders['canceled'].mean():.1%}")
print(orders["status"].value_counts(normalize=True).round(3))

orders["status"].value_counts().plot.barh(title="Delivery Status (theo đơn)")
save("01_delivery_status")

# %% 4. Theo phương thức giao – yếu tố chính
by_mode = ship.groupby("mode").apply(kpi, include_groups=False).loc[MODE_ORDER]
print(by_mode.round(3))
print("Phân bố độ trễ (ngày) theo mode, % đơn:")
print((pd.crosstab(ship["mode"], ship["delay"], normalize="index") * 100).loc[MODE_ORDER].round(1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
by_mode[["sched_days", "real_days"]].plot.bar(ax=axes[0], title="Số ngày cam kết vs thực tế", rot=0)
by_mode["late_rate"].plot.bar(ax=axes[1], title="Tỷ lệ trễ", rot=0, ylim=(0, 1))
save("02_mode_sched_vs_real")

pd.crosstab(ship["mode"], ship["delay"]).loc[MODE_ORDER].plot.bar(
    stacked=True, rot=0, title="Phân bố độ trễ (ngày) theo mode", figsize=(8, 4))
save("03_delay_distribution")

# %% 5. Theo địa lý – so với mức kỳ vọng theo mix phương thức giao
# expected = tỷ lệ trễ nếu khu vực có tỷ lệ trễ từng mode bằng trung bình toàn bộ.
# gap > 0: khu vực trễ hơn mức mà mix mode của nó giải thích được.
ship = ship.assign(expected=ship["mode"].map(ship.groupby("mode")["late"].mean()),
                   weekday=ship["order_date"].dt.day_name(),
                   hour=ship["order_date"].dt.hour)


def vs_expected(col):
    t = ship.groupby(col).agg(orders=("late", "size"), late_rate=("late", "mean"), expected=("expected", "mean"))
    t["gap"] = t["late_rate"] - t["expected"]
    return t.sort_values("gap")


print(vs_expected("Market").round(3))
by_region = vs_expected("Order Region")
print(by_region.round(3))
print(vs_expected("Order Country").query("orders >= 300").iloc[[*range(5), *range(-5, 0)]].round(3))

by_region["gap"].plot.barh(title="Tỷ lệ trễ thực tế - kỳ vọng theo region", figsize=(7, 7))
save("04_region_gap")

# %% 6. Theo thời gian
monthly = ship.pivot_table(index="month", columns="mode", values="late", aggfunc="mean")[MODE_ORDER]
volume = ship.groupby("month").size()
full = volume[volume >= 0.5 * volume.median()].index     # bỏ tháng ít dữ liệu (cuối 2017–2018)
print("Bỏ các tháng ít đơn:", [str(m) for m in volume.index.difference(full)])

ax = monthly.loc[full].plot(title="Tỷ lệ trễ theo tháng, theo mode", figsize=(10, 4))
ax.set_ylim(0, 1)
save("05_late_monthly_by_mode")

print(vs_expected("weekday").round(3))
by_hour = vs_expected("hour").sort_index()
print(by_hour.round(3))

by_hour[["late_rate", "expected"]].plot(title="Tỷ lệ trễ theo giờ đặt hàng", figsize=(9, 4), ylim=(0, 1))
save("06_late_by_hour")

# %% 7. Theo khách hàng / thanh toán
for col in ["Customer Segment", "Type"]:
    print(vs_expected(col).round(3), "\n")

# %% 8. Tóm tắt
s = kpi(ship)
print(f"""
OTD {s.otd_rate:.1%} | trễ {s.late_rate:.1%} | hủy {orders['canceled'].mean():.1%}
Mode trễ nhất: {by_mode['late_rate'].idxmax()} ({by_mode['late_rate'].max():.1%})
Đặt trước 12h vs từ 12h (gap so với kỳ vọng): {by_hour.loc[:11, 'gap'].mean():+.1%} vs {by_hour.loc[12:, 'gap'].mean():+.1%}
Region lệch kỳ vọng nhiều nhất: {by_region['gap'].abs().idxmax()} ({by_region.loc[by_region['gap'].abs().idxmax(), 'gap']:+.1%})
Biểu đồ: {OUT}
""")
# Ghi chú cho bước dự báo trễ: loại status, days_real, ship_date, delay (rò rỉ nhãn `late`).
# %% 9. Xuất bảng cấp đơn cho bước modeling
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)
orders.drop(columns=["month"]).to_parquet(PROCESSED / "orders.parquet")