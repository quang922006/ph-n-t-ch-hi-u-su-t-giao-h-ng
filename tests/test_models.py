# Kiểm thử src/02_models.py: chạy `python tests/test_models.py` (chạy lại cả mô hình, ~15 giây).
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]   # thư mục gốc repo
ns = runpy.run_path(str(ROOT / "src" / "02_models.py"))
orders, X, y = ns["orders"], ns["X"], ns["y"]
tr, va, te = ns["tr"], ns["va"], ns["te"]
proba_all, best, best_thr = ns["proba_all"], ns["best"], ns["best_thr"]
checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


# Bước 1: dữ liệu đầu vào
src = pd.read_parquet(ROOT / "data" / "processed" / "orders.parquet")
check("1. đã bỏ hết đơn hủy", len(orders) == (~src["canceled"]).sum() and not orders["canceled"].any())
check("1. Order Id không trùng", orders["Order Id"].is_unique)

# Bước 2: không rò rỉ nhãn
LEAK = {"status", "days_real", "delay", "on_time", "canceled", "late", "order_date"}
check("2. X không chứa cột rò rỉ / target", not LEAK & set(X.columns))
check("2. X không có giá trị rỗng", X.notna().all().all())

# Bước 3: chia theo thời gian, không chồng lấn
d = orders["order_date"]
check("3. train/val/test rời nhau, phủ hết", ((tr.astype(int) + va + te) == 1).all())
check("3. train < val < test theo thời gian", d[tr].max() < d[va].min() and d[va].max() < d[te].min())
check("3. tỷ lệ ~70/15/15", np.allclose([tr.mean(), va.mean(), te.mean()], [0.70, 0.15, 0.15], atol=0.01))

# Bước 5: baseline đúng bằng tỷ lệ trễ theo mode trên train
base_val = ns["proba_val"]["baseline_mode"]
expected = X.loc[va, "mode"].map(y[tr].groupby(X.loc[tr, "mode"]).mean()).to_numpy()
check("5. baseline = tỷ lệ trễ của mode trên train", np.allclose(base_val, expected))

# Bước 6: kiểm tra rò rỉ ngầm (permutation test): model trên nhãn thật phải hơn rõ model trên nhãn xáo.
# Không so với 0.5 cố định: mode quyết định mạnh tỷ lệ trễ ở val, nên model học nhiễu vẫn xếp
# các mode theo thứ tự ngẫu nhiên -> AUC nhãn xáo dao động rộng (đo được 0.39-0.51).
auc_shuffled = []
for seed in range(5):
    m = clone(ns["models"]["hgb"]).fit(X[tr], y[tr].sample(frac=1, random_state=seed).to_numpy())
    auc_shuffled.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
auc_real = roc_auc_score(y[va], ns["proba_val"]["hgb"])
check(f"6. AUC thật {auc_real:.3f} > nhãn xáo (max {max(auc_shuffled):.3f}) + 0.1",
      auc_real > max(auc_shuffled) + 0.1)
check(f"6. AUC thật < 0.95 (quá cao = nghi rò rỉ)", auc_real < 0.95)

# Quy tắc hybrid: đúng 100% trên toàn bộ dữ liệu, HGB chỉ học Second + Standard
RULE = ns["RULE"].to_numpy()
check("4. quy tắc First Class / Same Day đúng 100% (mọi split)",
      ((proba_all[RULE] >= 0.5) == y.to_numpy()[RULE]).all())
check("4. proba quy tắc chỉ là 0 hoặc 1", np.isin(proba_all[RULE], [0.0, 1.0]).all())
check("4. HGB hybrid chỉ dự báo Second + Standard",
      set(X.loc[~RULE, "mode"].unique()) == {"Second Class", "Standard Class"})

# Bước 7: hybrid không kém hgb toàn phần, ngưỡng hợp lệ
aucs = {n: roc_auc_score(y[va], p) for n, p in ns["proba_val"].items()}
check(f"7. AUC val hybrid {aucs['hybrid']:.4f} >= hgb {aucs['hgb']:.4f} - 0.005", aucs["hybrid"] >= aucs["hgb"] - 0.005)
check("7. ngưỡng trong (0, 1)", 0 < best_thr < 1)

# Bước 8: proba hợp lệ, model cuối fit trên train+val, kết quả tái lập được
check("8. proba trong [0,1], không NaN, đủ dòng",
      len(proba_all) == len(orders) and np.isfinite(proba_all).all() and ((proba_all >= 0) & (proba_all <= 1)).all())
refit = ns["fit_predict"](best, tr | va, ns["ALL"])
check("8. model cuối = fit trên train+val (tái lập)", np.allclose(refit, proba_all))
check("8. model test hơn baseline (AUC)",
      roc_auc_score(y[te], proba_all[te.to_numpy()]) > roc_auc_score(y[te], ns["baseline_test"]))

# Bước 9: model dùng giải thích chính là model cuối (phần HGB của hybrid)
check("9. permutation importance dùng model cuối",
      np.allclose(ns["models"][best].predict_proba(X[~RULE])[:, 1], proba_all[~RULE]))

# Bước 10: file xuất khớp dữ liệu
out = pd.read_csv(ROOT / "data" / "processed" / "predictions.csv", encoding="utf-8-sig")
check("10. predictions.csv đủ dòng, Order Id không trùng", len(out) == len(orders) and out["Order Id"].is_unique)
merged = out.merge(src[["late"]], left_on="Order Id", right_index=True, suffixes=("", "_src"))
check("10. cột late khớp dữ liệu gốc", (merged["late"] == merged["late_src"]).all())
thr_all = X["mode"].map(ns["mode_thr"][ns["THR_METRIC"]]).to_numpy()
check("10. late_pred = proba >= ngưỡng theo mode", (out["late_pred"].to_numpy() == (proba_all >= thr_all)).all())
check("7. ngưỡng theo mode trong (0, 1), đủ 4 mode",
      all(len(v) == 4 and all(0 < t < 1 for t in v.values()) for v in ns["mode_thr"].values()))
check("10. split khớp", (out["split"].to_numpy() == orders["split"].to_numpy()).all())

for name, ok in checks:
    print("PASS" if ok else "FAIL", name)
failed = [n for n, ok in checks if not ok]
print(f"\n{len(checks) - len(failed)}/{len(checks)} pass")
raise SystemExit(1 if failed else 0)
