# %% Setup
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Đường dẫn cứng: __file__ không có khi chạy từng cell trong VS Code
ROOT = Path(r"e:\phân tích hiệu suất giao hàng")
PROCESSED = ROOT / "data" / "processed"
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# %% 1. Đọc bảng đơn hàng đã làm sạch từ eda.py
orders = pd.read_parquet(PROCESSED / "orders.parquet")
orders = orders[~orders["canceled"]]          # bỏ đơn hủy
orders = orders.reset_index().sort_values("order_date", ignore_index=True)   # Order Id thành cột

# %% 2. Chọn feature (chỉ thông tin biết lúc đặt hàng) và target
# Không dùng status, days_real, delay, on_time: chỉ biết sau khi giao (rò rỉ nhãn).
# hour, weekday để dạng phân loại: EDA cho thấy tỷ lệ trễ nhảy bậc ở mốc 12h, không tuyến tính.
orders["hour"] = orders["order_date"].dt.hour.astype(str)
orders["weekday"] = orders["order_date"].dt.day_name()
CAT = ["mode", "Market", "Order Region", "Order Country", "Customer Segment", "Type", "hour", "weekday"]
NUM = ["items", "sales"]
TARGET = "late"
X, y = orders[CAT + NUM], orders[TARGET]

# %% 3. Chia train / validation / test theo order_date (70 / 15 / 15)
cut_val, cut_test = orders["order_date"].quantile([0.70, 0.85])
orders["split"] = np.select([orders["order_date"] < cut_val, orders["order_date"] < cut_test],
                            ["train", "val"], "test")
tr, va, te = (orders["split"].eq(s) for s in ["train", "val", "test"])
ALL = pd.Series(True, index=orders.index)
print(orders.groupby("split").agg(orders=(TARGET, "size"), late_rate=(TARGET, "mean"),
                                  start=("order_date", "min"), end=("order_date", "max")))


# %% 4. Tiền xử lý (encode biến phân loại, fit trên train)
# Nằm trong pipeline nên chỉ fit trên dữ liệu train của mỗi lần fit.
def preprocess():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False), CAT),
        ("num", StandardScaler(), NUM),
    ])


models = {
    "logistic": make_pipeline(preprocess(), LogisticRegression(max_iter=2000)),
    "hgb": make_pipeline(preprocess(), HistGradientBoostingClassifier(random_state=42)),
    # hybrid: quy tắc cho First Class / Same Day, HGB này chỉ học Second + Standard Class
    "hybrid": make_pipeline(preprocess(), HistGradientBoostingClassifier(random_state=42)),
}

# Quy tắc chốt cứng (EDA: đúng 100% trên toàn bộ dữ liệu):
# - First Class: luôn trễ (cam kết 1 ngày, luôn giao 2 ngày)
# - Same Day: đặt từ 12h thì trễ, trước 12h thì đúng hạn
RULE = X["mode"].isin(["First Class", "Same Day"])


def rule_proba(rows):
    Xr = X[rows]
    return np.where(Xr["mode"].eq("First Class"), 1.0, (Xr["hour"].astype(int) >= 12).astype(float))


# %% 5. Baseline: đoán theo shipping mode
# Xác suất trễ = tỷ lệ trễ của mode đó trên tập fit.
def fit_predict(name, fit, pred):
    """Fit model `name` trên các dòng `fit`, trả xác suất trễ cho các dòng `pred`."""
    if name == "baseline_mode":
        mode_rate = y[fit].groupby(X.loc[fit, "mode"]).mean()
        return X.loc[pred, "mode"].map(mode_rate).to_numpy()
    if name == "hybrid":
        out = np.empty(int(pred.sum()))
        is_rule = RULE[pred].to_numpy()
        out[is_rule] = rule_proba(pred & RULE)
        out[~is_rule] = (models["hybrid"].fit(X[fit & ~RULE], y[fit & ~RULE])
                         .predict_proba(X[pred & ~RULE])[:, 1])
        return out
    return models[name].fit(X[fit], y[fit]).predict_proba(X[pred])[:, 1]


rule_acc = ((rule_proba(tr) >= 0.5) == y[tr].to_numpy())[RULE[tr].to_numpy()].mean()
print(f"Quy tắc First Class / Same Day đúng {rule_acc:.2%} trên train")


def evaluate(y_true, proba, thr=0.5):
    pred = proba >= thr
    # Chỉ số trên xác suất (không phụ thuộc ngưỡng):
    # brier = MSE giữa xác suất và nhãn 0/1; r2 = 1 - brier / var(nhãn), tức phần phương sai giải thích được.
    return {"auc": roc_auc_score(y_true, proba), "log_loss": log_loss(y_true, proba),
            "brier": brier_score_loss(y_true, proba), "r2": r2_score(y_true, proba),
            "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred), "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred), "pred_late_rate": pred.mean()}


# %% 6. Train model (logistic regression, gradient boosting)
proba_val = {name: fit_predict(name, tr, va) for name in ["baseline_mode", *models]}

# %% 7. So sánh trên validation, chọn model và ngưỡng
print(pd.DataFrame({n: evaluate(y[va], p) for n, p in proba_val.items()}).T.round(4))

# Dùng hybrid theo thiết kế; bảng trên để so sánh với các model khác.
best = "hybrid"
# Ngưỡng tối đa accuracy trên validation
thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
best_thr = max(thresholds, key=lambda t: accuracy_score(y[va], proba_val[best] >= t))
print(f"Chọn: {best}, ngưỡng {best_thr}")

# Ngưỡng riêng cho từng mode, chọn trên validation.
# THR_METRIC: "f1" ưu tiên bắt đơn trễ (recall), "accuracy" ưu tiên đoán đúng tổng thể.
THR_METRIC = "f1"
METRICS = {"f1": lambda yt, p: f1_score(yt, p, zero_division=0), "accuracy": accuracy_score}
mode_va = X.loc[va, "mode"]


def thresholds_by_mode(metric):
    out = {}
    for m in sorted(mode_va.unique()):
        mask = (mode_va == m).to_numpy()
        scores = np.array([METRICS[metric](y[va][mask], proba_val[best][mask] >= t) for t in thresholds])
        # Nhiều ngưỡng cùng điểm cao nhất: lấy ngưỡng giữa dải, không lấy sát mép (dễ báo nhầm trên dữ liệu mới)
        tied = thresholds[scores == scores.max()]
        out[m] = float(tied[len(tied) // 2])
    return out


mode_thr = {k: thresholds_by_mode(k) for k in METRICS}
print("Ngưỡng theo mode:\n", pd.DataFrame(mode_thr))

# %% 8. Đánh giá 1 lần trên test
# Fit lại trên train + val, dự báo cho mọi đơn (dùng cho cả bước 10).
proba_all = fit_predict(best, tr | va, ALL)
baseline_test = fit_predict("baseline_mode", tr | va, te)
p_te = proba_all[te.to_numpy()]
thr_te = {k: X.loc[te, "mode"].map(v).to_numpy() for k, v in mode_thr.items()}
print(pd.DataFrame({
    f"{best} (1 ngưỡng {best_thr})": evaluate(y[te], p_te, best_thr),
    **{f"{best} (ngưỡng theo mode, {k})": evaluate(y[te], p_te, t) for k, t in thr_te.items()},
    "baseline_mode": evaluate(y[te], baseline_test),
}).T.round(4))

# Lỗi theo mode với ngưỡng đang dùng (THR_METRIC)
err = pd.DataFrame({"mode": X.loc[te, "mode"].to_numpy(), "late": y[te].to_numpy(),
                    "pred_late": p_te >= thr_te[THR_METRIC]})
err["bo_sot"] = err["late"].eq(1) & ~err["pred_late"]
err["bao_nham"] = err["late"].eq(0) & err["pred_late"]
print(err.groupby("mode")[["late", "pred_late", "bo_sot", "bao_nham"]].sum())

# %% 9. Giải thích model (permutation importance trên test)
# Mức giảm AUC khi xáo trộn ngẫu nhiên từng feature.
# hybrid: chỉ giải thích phần HGB (Second + Standard Class), phần quy tắc đã rõ.
if best != "baseline_mode":
    imp_rows = te & ~RULE if best == "hybrid" else te
    imp = permutation_importance(models[best], X[imp_rows], y[imp_rows], scoring="roc_auc",
                                 n_repeats=5, random_state=42)
    print(pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).round(4))

# %% 10. Xuất predictions.csv cho Power BI
# Dòng train/val là dự báo trên dữ liệu đã học: chỉ dùng cột split = "test" để đánh giá.
thr_all = X["mode"].map(mode_thr[THR_METRIC]).to_numpy()
out = orders[["Order Id", "order_date", "split", "mode", "Market", "Order Region", "Order Country",
              "Customer Segment", TARGET]].assign(late_proba=proba_all.round(4),
                                                  threshold=thr_all,
                                                  late_pred=(proba_all >= thr_all).astype(int),
                                                  model=best)
out.to_csv(PROCESSED / "predictions.csv", index=False, encoding="utf-8-sig")
print(f"Đã lưu {len(out):,} dòng: {PROCESSED / 'predictions.csv'}")
