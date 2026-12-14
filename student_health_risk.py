"""
預測學生健康風險 - Kaggle Playground Series S6E7
任務：多分類 (health_condition，三類)，評分指標：Balanced Accuracy
流程：讀資料 -> 基本 EDA -> 特徵處理 -> 5 折交叉驗證 LightGBM
      -> 機率權重微調(針對 balanced accuracy) -> 輸出 submission.csv

用法：
  1. Kaggle Notebook：加入比賽資料後直接執行（DATA_DIR 自動判斷）
  2. 本機：把 train.csv / test.csv / sample_submission.csv 放在同一資料夾，
          設定環境變數或修改 DATA_DIR
安裝：pip install pandas numpy scikit-learn lightgbm matplotlib
"""
import os
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, classification_report

# ----------------------------- 設定 -----------------------------
KAGGLE_DIR = "/kaggle/input/playground-series-s6e7"
DATA_DIR = os.environ.get(
    "DATA_DIR",
    KAGGLE_DIR if os.path.isdir(KAGGLE_DIR) else "data"
)
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TARGET = "health_condition"
ID_COL = "id"
N_FOLDS = 5
SEED = 42

# ----------------------------- 1. 讀資料 -----------------------------
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
sample_sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
print("train:", train.shape, "| test:", test.shape)

# ----------------------------- 2. 基本 EDA -----------------------------
print("\n[類別分布]")
print(train[TARGET].value_counts())
print(train[TARGET].value_counts(normalize=True).round(4))
print("\n[缺失值]")
print(train.isna().sum()[lambda s: s > 0])

# ----------------------------- 3. 特徵處理 -----------------------------
classes = sorted(train[TARGET].unique())
cls2idx = {c: i for i, c in enumerate(classes)}
y = train[TARGET].map(cls2idx).values

feat_cols = [c for c in train.columns if c not in (TARGET, ID_COL)]
X = train[feat_cols].copy()
X_test = test[feat_cols].copy()

# 文字欄位 -> category（train/test 共用同一組類別，避免編碼不一致）
cat_cols = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(X[c])
            and not pd.api.types.is_bool_dtype(X[c])]
for c in cat_cols:
    cats = sorted(set(X[c].dropna().astype(str)) | set(X_test[c].dropna().astype(str)))
    X[c] = pd.Categorical(X[c].astype("object"), categories=cats)
    X_test[c] = pd.Categorical(X_test[c].astype("object"), categories=cats)
print(f"\n特徵數：{len(feat_cols)}（類別欄位 {len(cat_cols)} 個）")

# ----------------------------- 4. 交叉驗證訓練 -----------------------------
params = dict(
    objective="multiclass", num_class=len(classes),
    learning_rate=0.05, n_estimators=3000,
    num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    class_weight="balanced",          # 類別不平衡 -> 對應 balanced accuracy
    random_state=SEED, n_jobs=-1, verbose=-1,
)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof = np.zeros((len(X), len(classes)))
test_pred = np.zeros((len(X_test), len(classes)))
importance = pd.Series(0.0, index=feat_cols)

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X.iloc[tr_idx], y[tr_idx],
        eval_set=[(X.iloc[va_idx], y[va_idx])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    oof[va_idx] = model.predict_proba(X.iloc[va_idx])
    test_pred += model.predict_proba(X_test) / N_FOLDS
    importance += pd.Series(model.feature_importances_, index=feat_cols) / N_FOLDS
    score = balanced_accuracy_score(y[va_idx], oof[va_idx].argmax(1))
    print(f"Fold {fold + 1}: balanced acc = {score:.5f} (best iter {model.best_iteration_})")

base_score = balanced_accuracy_score(y, oof.argmax(1))
print(f"\nOOF balanced accuracy (原始)：{base_score:.5f}")

# ----------------------------- 5. 機率權重微調 -----------------------------
# 對每個類別的機率乘上權重，在 OOF 上搜尋能讓 balanced accuracy 最高的組合
grid = np.arange(0.5, 2.55, 0.1)
best_w, best_score = np.ones(len(classes)), base_score
for w_rest in itertools.product(grid, repeat=len(classes) - 1):
    w = np.array((1.0,) + w_rest)          # 第一個類別固定為 1，避免重複搜尋
    s = balanced_accuracy_score(y, (oof * w).argmax(1))
    if s > best_score:
        best_w, best_score = w, s
print(f"OOF balanced accuracy (權重微調後)：{best_score:.5f}，權重={np.round(best_w, 2)}")

# ----------------------------- 6. 報告與圖表 -----------------------------
final_oof = (oof * best_w).argmax(1)
print("\n[分類報告]")
print(classification_report(y, final_oof, target_names=[str(c) for c in classes], digits=4))

cm = confusion_matrix(y, final_oof, normalize="true")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
im = axes[0].imshow(cm, cmap="Blues")
axes[0].set_xticks(range(len(classes)), classes, rotation=30)
axes[0].set_yticks(range(len(classes)), classes)
axes[0].set_title("Confusion matrix (row-normalized)")
for i, j in itertools.product(range(len(classes)), repeat=2):
    axes[0].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center")
importance.sort_values().tail(15).plot.barh(ax=axes[1], title="Top 15 feature importance")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "report.png"), dpi=150)

# ----------------------------- 7. 輸出 submission -----------------------------
pred_labels = [classes[i] for i in (test_pred * best_w).argmax(1)]
submission = sample_sub.copy()
submission[submission.columns[1]] = pred_labels   # 第二欄即預測欄位
submission.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False)
print("\n已輸出 submission.csv 與 report.png")