# Vẽ biểu đồ báo cáo hiệu suất giao hàng.
# Chạy: python src/03_charts.py  -> PNG trong reports/figures/
# Cần chạy src/01_eda.py trước. Script chạy lại src/02_models.py (~15 giây).
import contextlib
import io
import runpy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]   # thư mục gốc repo
OUT = ROOT / "reports" / "figures"

# Màu: 4 phương thức giao = 4 slot categorical đầu (đã kiểm tra CVD), trạng thái dùng màu status.
MODE_ORDER = ["Same Day", "First Class", "Second Class", "Standard Class"]
MODE_COLOR = dict(zip(MODE_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
SERIES = "#257de0"                  # 1 chuỗi -> 1 màu
LATE, WARN, MUTED = "#dc3c3d", "#fbb315", "#c9c9c9"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})
PCT = PercentFormatter(1, decimals=0)


def header(fig, title, sub):
    # Đặt tiêu đề/phụ đề phía trên mép figure theo khoảng cách cố định (points), không phụ thuộc chiều cao figure
    def above(points):
        return fig.transFigure + ScaledTranslation(0, points / 72, fig.dpi_scale_trans)
    fig.text(0.01, 1, title, transform=above(20), va="bottom", ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 1, sub, transform=above(4), va="bottom", ha="left", color=INK2, fontsize=10)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("Đã lưu", name)


# %% Dữ liệu
orders = pd.read_parquet(ROOT / "data" / "processed" / "orders.parquet")
ship = orders[~orders["canceled"]].copy()
ship["hour"] = ship["order_date"].dt.hour
ship["expected"] = ship["mode"].map(ship.groupby("mode")["late"].mean())   # tỷ lệ trễ kỳ vọng theo mix mode

with contextlib.redirect_stdout(io.StringIO()):
    M = runpy.run_path(str(ROOT / "src" / "02_models.py"))


# %% 01. Tình trạng giao hàng
status = orders["status"].value_counts().reindex(
    ["Late delivery", "Advance shipping", "Shipping on time", "Shipping canceled"])
labels = ["Giao trễ", "Giao sớm", "Giao đúng hạn", "Hủy"]
fig, ax = plt.subplots(figsize=(8, 3.4))
share = status / status.sum()
ax.barh(labels[::-1], share[::-1], color=[MUTED, MUTED, MUTED, LATE], height=0.6)
for i, (s, n) in enumerate(zip(share[::-1], status[::-1])):
    ax.text(s + 0.01, i, f"{s:.1%}  ({n:,} đơn)", va="center", color=INK)
ax.xaxis.set_major_formatter(PCT); ax.set_xlim(0, 0.75); ax.grid(axis="y", visible=False)
header(fig, "Hơn một nửa số đơn giao trễ", f"Tỷ lệ theo đơn hàng, {len(orders):,} đơn (01/2015–01/2018)")
fig.subplots_adjust(top=0.9)
save(fig, "01_tinh_trang_giao_hang")

# %% 02. Cam kết vs thực tế theo mode
g = ship.groupby("mode")[["days_sched", "days_real"]].mean().loc[MODE_ORDER[::-1]]
fig, ax = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(g))
ax.hlines(y, g["days_sched"], g["days_real"], color=AXIS, linewidth=2)
ax.scatter(g["days_sched"], y, s=80, color=INK2, label="Cam kết", zorder=3, edgecolor="white", linewidth=2)
ax.scatter(g["days_real"], y, s=80, color=SERIES, label="Thực tế (trung bình)", zorder=3, edgecolor="white", linewidth=2)
for i, (s, r) in enumerate(zip(g["days_sched"], g["days_real"])):
    ax.text(r + 0.12, i, f"{r:.1f} ngày ({round(r - s, 1) + 0.0:+.1f})", va="center")
ax.set_yticks(y, g.index); ax.set_xlim(-0.3, 5.6); ax.set_xlabel("Số ngày giao")
ax.grid(axis="y", visible=False); ax.legend(loc="upper right", ncols=2)
header(fig, "First Class và Second Class giao chậm gấp đôi cam kết",
       "Số ngày cam kết so với số ngày giao thực tế trung bình, đơn không hủy")
fig.subplots_adjust(top=0.9)
save(fig, "02_cam_ket_vs_thuc_te")

# %% 03. Tỷ lệ trễ theo mode
rate = ship.groupby("mode")["late"].mean().loc[MODE_ORDER[::-1]]
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.barh(rate.index, rate, color=SERIES, height=0.6)
for i, v in enumerate(rate):
    ax.text(v + 0.01, i, f"{v:.1%}", va="center")
ax.axvline(ship["late"].mean(), color=INK2, linewidth=1)
ax.text(ship["late"].mean(), 3.55, f" Chung {ship['late'].mean():.1%}", color=INK2, va="bottom", fontsize=9)
ax.xaxis.set_major_formatter(PCT); ax.set_xlim(0, 1.1); ax.grid(axis="y", visible=False)
header(fig, "Tỷ lệ trễ phụ thuộc gần như hoàn toàn vào phương thức giao", "Tỷ lệ đơn giao trễ, đơn không hủy")
fig.subplots_adjust(top=0.9)
save(fig, "03_ty_le_tre_theo_mode")

# %% 04. Phân bố độ trễ theo mode
dist = pd.crosstab(ship["mode"], ship["delay"], normalize="index")
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
for ax, mode in zip(axes, MODE_ORDER):
    d = dist.loc[mode]
    ax.bar(d.index, d.values, color=[LATE if k > 0 else MUTED for k in d.index], width=0.8)
    ax.set_title(mode, fontsize=11)
    ax.set_xticks(range(-2, 5)); ax.grid(axis="x", visible=False)
    ax.set_xlabel("Độ trễ (ngày)")
axes[0].yaxis.set_major_formatter(PCT); axes[0].set_ylabel("% đơn")
axes[-1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=LATE), plt.Rectangle((0, 0), 1, 1, color=MUTED)],
                labels=["Trễ (> 0)", "Đúng hạn / sớm"], loc="upper right")
header(fig, "Second Class và Standard Class: số ngày giao rải đều, không có quy luật",
       "Phân bố độ trễ = số ngày thực tế − số ngày cam kết")
fig.subplots_adjust(top=0.9, wspace=0.08)
save(fig, "04_phan_bo_do_tre")

# %% 05. Same Day theo giờ đặt
sd = ship[ship["mode"] == "Same Day"]
cnt = pd.crosstab(sd["hour"], sd["late"]).reindex(columns=[0, 1], fill_value=0)
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(cnt.index, cnt[0], color=MUTED, width=0.8, label="Đúng hạn")
ax.bar(cnt.index, cnt[1], bottom=cnt[0], color=LATE, width=0.8, label="Trễ")
ax.axvline(11.5, color=INK, linewidth=1)
ax.text(11.6, cnt.sum(axis=1).max() * 1.02, "Mốc 12h", va="bottom")
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Giờ đặt hàng"); ax.set_ylabel("Số đơn")
ax.grid(axis="x", visible=False); ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.0))
ax.set_ylim(0, cnt.sum(axis=1).max() * 1.2)
header(fig, "Same Day: đặt trước 12h luôn đúng hạn, từ 12h luôn trễ",
       f"Số đơn Same Day theo giờ đặt, {len(sd):,} đơn không hủy")
fig.subplots_adjust(top=0.9)
save(fig, "05_same_day_theo_gio")


# %% 06. Các yếu tố không ảnh hưởng (chênh lệch so với kỳ vọng theo mix mode)
def gap(key):
    t = ship.groupby(key).agg(n=("late", "size"), late=("late", "mean"), exp=("expected", "mean"))
    return t["late"] - t["exp"]


WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
panels = {
    "Thị trường": gap("Market"),
    "Nhóm khách hàng": gap("Customer Segment"),
    "Hình thức thanh toán": gap("Type"),
    "Ngày trong tuần": gap(ship["order_date"].dt.day_name()).reindex(WD).set_axis(
        ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]),
    "Cuối tuần": gap(np.where(ship["order_date"].dt.dayofweek >= 5, "Cuối tuần", "Ngày thường")),
    "Số dòng sản phẩm/đơn": gap(ship["items"].clip(upper=5).map(lambda k: "5+" if k == 5 else str(k))),
}
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
for ax, (name, s) in zip(axes.flat, panels.items()):
    s = s[::-1]
    ax.barh(s.index.astype(str), s.values, color=SERIES, height=0.6)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_xlim(-0.1, 0.1); ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(name, fontsize=11); ax.grid(axis="y", visible=False)
header(fig, "Khu vực, thời gian, khách hàng, thanh toán, số lượng: không ảnh hưởng đến tỷ lệ trễ",
       "Tỷ lệ trễ thực tế − tỷ lệ trễ kỳ vọng theo mix phương thức giao (điểm %). Thang ±10 điểm %, mọi thanh đều < 1 điểm")
fig.subplots_adjust(top=0.9, hspace=0.35, wspace=0.45)
save(fig, "06_yeu_to_khong_anh_huong")

# %% 07. Theo khu vực nhận hàng
reg = ship.groupby("Order Region").agg(n=("late", "size"), late=("late", "mean"), exp=("expected", "mean"))
reg["gap"] = reg["late"] - reg["exp"]
reg = reg.sort_values("gap")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(reg.index, reg["gap"], color=[MUTED if n < 1000 else SERIES for n in reg["n"]], height=0.65)
ax.axvline(0, color=INK2, linewidth=1)
for i, (v, n) in enumerate(zip(reg["gap"], reg["n"])):
    ax.text(0.1, i, f"{n:,} đơn", va="center", ha="right", color=INK2, fontsize=9)
ax.set_xlim(-0.1, 0.1); ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1])
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.grid(axis="y", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SERIES), plt.Rectangle((0, 0), 1, 1, color=MUTED)],
          labels=["≥ 1.000 đơn", "< 1.000 đơn (dễ nhiễu)"], loc="upper left")
header(fig, "Không khu vực nào trễ bất thường", "Tỷ lệ trễ thực tế − kỳ vọng theo mix phương thức giao, theo khu vực nhận")
fig.subplots_adjust(top=0.96)
save(fig, "07_khu_vuc")

# %% 08. Xu hướng theo tháng
monthly = ship.pivot_table(index=ship["order_date"].dt.to_period("M").dt.to_timestamp(),
                           columns="mode", values="late", aggfunc="mean")[MODE_ORDER]
fig, ax = plt.subplots(figsize=(11, 4.2))
# Nhãn cuối đường: giãn cách tối thiểu 0.06 để không chồng nhau
ends = monthly.iloc[-1].sort_values()
label_y = np.maximum.accumulate(ends.to_numpy() - 0.06 * np.arange(len(ends))) + 0.06 * np.arange(len(ends))
for mode in MODE_ORDER:
    ax.plot(monthly.index, monthly[mode], color=MODE_COLOR[mode], linewidth=2, label=mode)
for mode, ly in zip(ends.index, label_y):
    ax.text(monthly.index[-1] + pd.Timedelta(days=20), ly, mode, va="center", fontsize=9, clip_on=False)
ax.yaxis.set_major_formatter(PCT); ax.set_ylim(0, 1.05); ax.set_ylabel("Tỷ lệ trễ")
ax.set_xlim(monthly.index[0], monthly.index[-1]); ax.grid(axis="x", visible=False)
ax.legend(loc="lower left", ncols=4, bbox_to_anchor=(0, 1.0))
header(fig, "Tỷ lệ trễ ổn định suốt 3 năm, không cải thiện", "Tỷ lệ trễ theo tháng đặt hàng và phương thức giao")
fig.subplots_adjust(top=0.9)
save(fig, "08_xu_huong_thang")

# %% 09. So sánh mô hình trên test
y, te, tr, va, ALL = M["y"], M["te"], M["tr"], M["va"], M["ALL"]
yt = y[te]
names = {"baseline_mode": "Baseline (theo mode)", "logistic": "Logistic", "hgb": "HGB toàn phần", "hybrid": "Hybrid (quy tắc + HGB)"}
proba_te = {n: (M["baseline_test"] if n == "baseline_mode" else M["proba_all"][te.to_numpy()] if n == M["best"]
                else M["fit_predict"](n, tr | va, te)) for n in names}
thr_te = M["X"].loc[te, "mode"].map(M["mode_thr"]["accuracy"]).to_numpy()
scores = pd.DataFrame({
    "AUC": {names[n]: roc_auc_score(yt, p) for n, p in proba_te.items()},
    "Accuracy": {names[n]: accuracy_score(yt, p >= (thr_te if n == "hybrid" else 0.5)) for n, p in proba_te.items()},
}).iloc[::-1]
# Mức trần: tỷ lệ trễ theo mode × (trước/sau 12h) tính ngay trên test, cận trên tham khảo
key = [M["X"].loc[te, "mode"], M["X"].loc[te, "hour"].astype(int) >= 12]
ceiling = yt.groupby(key).transform("mean")
refs = {"AUC": [(0.5, "Đoán bừa"), (roc_auc_score(yt, ceiling), "Mức trần")],
        "Accuracy": [(yt.mean(), "Đoán tất cả trễ"), (accuracy_score(yt, ceiling >= 0.5), "Mức trần")]}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for ax, col in zip(axes, ["AUC", "Accuracy"]):
    s = scores[col]
    ax.scatter(s, s.index, s=90, color=[SERIES if "Hybrid" in i else INK2 for i in s.index], zorder=3,
               edgecolor="white", linewidth=2)
    for i, v in enumerate(s):
        ax.text(v, i + 0.22, f"{v:.3f}" if col == "AUC" else f"{v:.1%}", ha="center", fontsize=9)
    for v, lab in refs[col]:
        ax.axvline(v, color=AXIS, linewidth=1)
        ax.text(v, -0.75, lab, ha="center", va="top", color=INK2, fontsize=9)
    ax.set_title(col, fontsize=11); ax.grid(axis="y", visible=False)
    ax.set_xlim(0.45, 0.82); ax.set_ylim(-0.9, len(s) - 0.4)
    if col == "Accuracy":
        ax.xaxis.set_major_formatter(PCT)
header(fig, "Mô hình đã chạm mức trần: hơn baseline khoảng 3 điểm",
       f"Đánh giá trên tập test ({te.sum():,} đơn, 09/2017–01/2018). Mức trần = tỷ lệ trễ theo mode × trước/sau 12h tính ngay trên test")
fig.subplots_adjust(top=0.9, wspace=0.08)
save(fig, "09_so_sanh_mo_hinh")

# %% 10. Lỗi dự báo theo mode (hybrid, ngưỡng đang dùng trong 02_models.py)
X = M["X"]
pred = M["proba_all"] >= X["mode"].map(M["mode_thr"][M["THR_METRIC"]]).to_numpy()
e = pd.DataFrame({"mode": X["mode"], "late": y, "pred": pred})[te.to_numpy()]
e["kq"] = np.select([e["late"].eq(e["pred"].astype(int)), e["late"].eq(1)], ["Đúng", "Bỏ sót"], "Báo nhầm")
tab = pd.crosstab(e["mode"], e["kq"]).reindex(index=MODE_ORDER[::-1], columns=["Đúng", "Bỏ sót", "Báo nhầm"],
                                               fill_value=0)
fig, ax = plt.subplots(figsize=(9, 3.4))
left = np.zeros(len(tab))
for col, color in zip(tab.columns, [MUTED, LATE, WARN]):
    ax.barh(tab.index, tab[col], left=left, color=color, height=0.6, label=col, edgecolor="white", linewidth=2)
    for i, (l, v) in enumerate(zip(left, tab[col])):
        if v > 250:
            ax.text(l + v / 2, i, f"{v:,}", ha="center", va="center", color="#0b0b0b" if color == WARN else INK)
    left += tab[col].to_numpy()
ax.set_xlabel("Số đơn"); ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", ncols=3, bbox_to_anchor=(1, 1.0))
header(fig, "Mọi lỗi dự báo nằm ở Second Class và Standard Class",
       f"Kết quả dự báo trên tập test theo phương thức giao (ngưỡng theo tiêu chí '{M['THR_METRIC']}')")
fig.subplots_adjust(top=0.9)
save(fig, "10_loi_du_bao_theo_mode")

# %% 11. Kịch bản sửa cam kết
pm = ship["order_date"].dt.hour >= 12


def late_rate(fc, sd_pm, sc, st):
    commit = ship["mode"].map({"First Class": fc, "Second Class": sc, "Standard Class": st, "Same Day": 0})
    commit = commit.where(~(ship["mode"].eq("Same Day") & pm), sd_pm)
    return (ship["days_real"] > commit).mean()


scen = pd.Series({
    "Hiện tại": late_rate(1, 0, 2, 4),
    "First Class 2 ngày\nSame Day sau 12h: 1 ngày": late_rate(2, 1, 2, 4),
    "+ Second Class\n4 ngày": late_rate(2, 1, 4, 4),
    "+ Standard Class\n5 ngày": late_rate(2, 1, 4, 5),
    "Second & Standard\n6 ngày": late_rate(2, 1, 6, 6),
})
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.bar(scen.index, scen, color=[INK2] + [SERIES] * (len(scen) - 1), width=0.55)
for i, v in enumerate(scen):
    ax.text(i, v + 0.015, f"{v:.1%}", ha="center", fontweight="bold" if i == 0 else None)
ax.yaxis.set_major_formatter(PCT); ax.set_ylim(0, 0.7); ax.set_ylabel("Tỷ lệ trễ"); ax.grid(axis="x", visible=False)
header(fig, "Sửa cam kết giảm tỷ lệ trễ mạnh hơn mọi mô hình",
       "Tỷ lệ trễ nếu đổi số ngày cam kết (các bước cộng dồn), tính lại trên dữ liệu giao thực tế")
fig.subplots_adjust(top=0.9)
save(fig, "11_kich_ban_cam_ket")

# %% 12. Mức độ quan trọng của biến (phần HGB của hybrid)
VI = {"mode": "Phương thức giao", "hour": "Giờ đặt", "weekday": "Thứ trong tuần", "Type": "Hình thức thanh toán",
      "Order Region": "Khu vực", "Order Country": "Quốc gia", "Market": "Thị trường", "sales": "Giá trị đơn",
      "items": "Số dòng sản phẩm", "Customer Segment": "Nhóm khách hàng"}
imp = pd.Series(M["imp"].importances_mean, index=X.columns).rename(VI).sort_values()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(imp.index, imp.clip(lower=0), color=SERIES, height=0.6)
for i, v in enumerate(imp):
    ax.text(max(v, 0) + 0.002, i, f"{round(v, 3) + 0.0:.3f}", va="center", fontsize=9)
ax.set_xlabel("AUC giảm khi xáo trộn biến"); ax.grid(axis="y", visible=False); ax.set_xlim(0, imp.max() * 1.2)
header(fig, "Trong Second và Standard Class, chỉ phương thức giao có tác dụng",
       "Permutation importance của HGB trong mô hình hybrid, trên tập test")
fig.subplots_adjust(top=0.9)
save(fig, "12_muc_do_quan_trong")
