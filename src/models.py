"""NV5: Huan luyen, so sanh, hieu chinh mo hinh du doan nop bai.
Chay tu thu muc goc: python src/models.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import (
    GroupShuffleSplit, GroupKFold, cross_val_score, RandomizedSearchCV
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, roc_auc_score,
    average_precision_score, precision_recall_curve, auc, brier_score_loss
)
from threadpoolctl import threadpool_limits

# Dung danh sach 26 cot dung voi features.py cua NV3.
FEATURE_COLUMNS = [
    "assessment_type", "weight", "deadline_day", "order_in_module",
    "gap_prev_days", "module_length", "crowding_7d", "crowding_14d",
    "weight_due_7d", "other_crowding_7d", "other_crowding_14d",
    "gender", "region", "highest_education", "imd_band", "age_band",
    "num_of_prev_attempts", "studied_credits", "disability",
    "date_registration", "clicks_14d", "active_days_14d", "clicks_total",
    "prior_late", "prior_mean_lateness", "has_history"
]
CAT = ["assessment_type", "gender", "region", "highest_education",
       "imd_band", "age_band", "disability"]
REDUCED = [
    "assessment_type", "weight", "crowding_7d", "crowding_14d",
    "weight_due_7d", "other_crowding_7d", "other_crowding_14d",
    "num_of_prev_attempts", "studied_credits", "age_band",
    "highest_education", "prior_late"
]
FULL = FEATURE_COLUMNS
LEAKY = {"date_submitted", "score", "lateness_days", "final_result",
         "date_unregistration", "is_banked", "status", "id_student",
         "id_assessment", "prior_mean_score_proxy"}
SEED = 42
LABELS = ["ON_TIME", "LATE", "NOT_SUBMITTED"]
ARTIFACTS = Path("artifacts")
REPORT = Path("report")
FIGURES = Path("figures")


def prepare_features(df, columns):
    """Chuan hoa kieu du lieu; khong hoc thong ke tu test."""
    X = df[columns].copy()
    assert not set(X.columns) & LEAKY
    for col in X:
        if col in CAT:
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
    return X


def split(df):
    """Chia 80/20 theo id_student, khong theo tung dong."""
    if df["id_student"].isna().any():
        raise ValueError("id_student bi thieu")
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    tr, te = next(splitter.split(df, groups=df["id_student"]))
    train, test = df.iloc[tr].copy(), df.iloc[te].copy()
    assert not set(train.id_student) & set(test.id_student)
    for part in (train, test):
        if set(part.status.unique()) != set(LABELS):
            raise ValueError("Train/test can du 3 nhan; kiem tra du lieu NV3.")
    return train, test


def estimators():
    """Bốn mô hình cơ sở; RF/HGB dùng tham số mặc định."""
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(class_weight="balanced",
                                      max_iter=1000, random_state=SEED),
        "rf": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "hist": HistGradientBoostingClassifier(random_state=SEED)
    }


def make_pipeline(columns, estimator):
    """Xu ly thieu va ma hoa chi duoc fit trong train/CV."""
    cat = [c for c in columns if c in CAT]
    num = [c for c in columns if c not in CAT]
    numeric = Pipeline([
        ("fill", SimpleImputer(strategy="median", add_indicator=True,
                               keep_empty_features=True)),
        ("scale", StandardScaler())
    ])
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    pre = ColumnTransformer([
        ("num", numeric, num),
        ("cat", categorical, cat)
    ], sparse_threshold=0)
    return Pipeline([("prep", pre), ("clf", estimator)])


def metrics(model, X, y):
    """Macro-F1 ba lop; ROC-AUC, PR-AUC, AP, Brier cho rui ro."""
    pred = model.predict(X)
    probs = model.predict_proba(X)
    labels = list(model.classes_)
    p_risk = 1 - probs[:, labels.index("ON_TIME")]
    actual = (y != "ON_TIME").astype(int)
    precision, recall, _ = precision_recall_curve(actual, p_risk)
    return {
        "macro_f1": f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(actual, p_risk),
        "pr_auc": auc(recall, precision),
        "average_precision": average_precision_score(actual, p_risk),
        "brier": brier_score_loss(actual, p_risk)
    }


def train_and_evaluate(X_train, X_test, y_train, y_test, model_name):
    """Ham co ban theo de bai: chay sau khi da chia theo sinh vien."""
    model = make_pipeline(list(X_train.columns), estimators()[model_name])
    with threadpool_limits(limits=2):
        model.fit(prepare_features(X_train, list(X_train.columns)), y_train)
        result = metrics(model, prepare_features(X_test, list(X_train.columns)), y_test)
    return model, result


def evaluate(name, model, X, y, cv_score, rows, calibrated=False):
    """Ghi ket qua test; khong dung test de chon tham so."""
    result = metrics(model, X, y)
    rows.append({"model": name, "cv_macro_f1_base": cv_score,
                 "calibrated": calibrated, **result})
    pred = model.predict(X)
    pd.DataFrame(classification_report(
        y, pred, labels=LABELS, output_dict=True, zero_division=0
    )).T.to_csv(REPORT / f"classification_{name}.csv")
    pd.DataFrame(confusion_matrix(y, pred, labels=LABELS),
                 index=LABELS, columns=LABELS).to_csv(
                     REPORT / f"confusion_{name}.csv")
    print(f"Test {name}: macro-F1 = {result['macro_f1']:.4f}", flush=True)
    return 1 - model.predict_proba(X)[:, list(model.classes_).index("ON_TIME")]


def plot_calibration(y, probabilities):
    """So sanh xac suat rui ro du doan va ty le that."""
    actual = (y != "ON_TIME").astype(int)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
    points = []
    for name, prob in probabilities.items():
        obs, avg = calibration_curve(actual, prob, n_bins=10, strategy="quantile")
        ax.plot(avg, obs, "o-", label=name)
        for x, v in zip(avg, obs):
            points.append({"model": name, "predicted": x, "observed": v})
    ax.set(xlabel="Predicted probability of risk",
           ylabel="Observed risk rate", title="Calibration curve",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "calibration.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(points).to_csv(REPORT / "calibration_points.csv", index=False)


def run(df):
    """NV5: chon mo hinh theo CV, khoa lua chon roi moi danh gia test."""
    for folder in (ARTIFACTS, REPORT, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    train, test = split(df)
    y, yt = train.status, test.status
    X = prepare_features(train, FULL)
    Xt = prepare_features(test, FULL)
    XR = prepare_features(train, REDUCED)
    XRt = prepare_features(test, REDUCED)
    cv = list(GroupKFold(n_splits=5).split(X, y, groups=train.id_student))
    for tr, va in cv:
        assert not set(train.iloc[tr].id_student) & set(train.iloc[va].id_student)
        if set(y.iloc[tr].unique()) != set(LABELS):
            raise ValueError("Mot fold train khong du 3 nhan.")
    print("Train:", X.shape, "- Test:", Xt.shape, flush=True)
    print("Bat dau GroupKFold(5). Qua trinh co the mat nhieu thoi gian.", flush=True)

    # Chua dung tap test de tinh chon mo hinh.
    configs, scores = {}, {}
    for name, est in estimators().items():
        print("CV mo hinh:", name, flush=True)
        p = make_pipeline(FULL, est)
        val = cross_val_score(p, X, y, cv=cv, scoring="f1_macro",
                              n_jobs=1, error_score="raise")
        configs[name] = p
        scores[name] = float(val.mean())
        print("CV macro-F1:", scores[name], flush=True)

    grids = {
        "logistic": {"clf__C": [.01, .1, 1, 10, 30]},
        "rf": {
            "clf__max_depth": [8, 12, 18, 24],
            "clf__min_samples_leaf": [2, 5, 10, 20],
            "clf__n_estimators": [60, 100]
        }
    }
    for name, params in grids.items():
        print("RandomizedSearchCV:", name, flush=True)
        search = RandomizedSearchCV(
            configs[name], params, n_iter=5, cv=cv, scoring="f1_macro",
            random_state=SEED, n_jobs=1, refit=False, error_score="raise",
            verbose=1
        )
        search.fit(X, y)
        tag = name + "_tuned"
        configs[tag] = clone(configs[name]).set_params(**search.best_params_)
        scores[tag] = float(search.best_score_)
        print("Best:", search.best_params_, scores[tag], flush=True)

    best = max((n for n in configs if n != "dummy"), key=scores.get)
    rf_best = max(("rf", "rf_tuned"), key=scores.get)

    # Mo hinh giao dien: chon giua Logistic va HGB de giu file nho.
    reduced_configs = {
        "reduced_logistic": make_pipeline(REDUCED,
                         clone(configs["logistic_tuned"].named_steps["clf"])),
        "reduced_hist": make_pipeline(REDUCED, estimators()["hist"])
    }
    for name, p in reduced_configs.items():
        print("CV mo hinh rut gon:", name, flush=True)
        scores[name] = float(cross_val_score(
            p, XR, y, cv=cv, scoring="f1_macro", n_jobs=1,
            error_score="raise").mean())
    reduced_best = max(reduced_configs, key=scores.get)
    print("Da chot mo hinh:", best, "| Rut gon:", reduced_best, flush=True)

    # Tu day moi dung test, moi mo hinh danh gia mot luot.
    rows, probabilities = [], {}
    for name, pipeline in configs.items():
        print("Fit va danh gia:", name, flush=True)
        model = clone(pipeline).fit(X, y)
        p = evaluate(name, model, Xt, yt, scores[name], rows)
        if name == best:
            probabilities["Full before calibration"] = p
        if name == rf_best:
            joblib.dump(model, ARTIFACTS / "rf.joblib", compress=3)
        del model

    print("Hieu chinh sigmoid mo hinh day du...", flush=True)
    full = CalibratedClassifierCV(estimator=clone(configs[best]),
                     method="sigmoid", cv=cv, ensemble=False, n_jobs=1)
    full.fit(X, y)
    probabilities["Full calibrated"] = evaluate(
        "full_calibrated", full, Xt, yt, scores[best], rows, True)
    joblib.dump(full, ARTIFACTS / "full.joblib", compress=3)
    del full

    print("Hieu chinh sigmoid mo hinh rut gon...", flush=True)
    reduced = CalibratedClassifierCV(estimator=clone(reduced_configs[reduced_best]),
                         method="sigmoid", cv=cv, ensemble=False, n_jobs=1)
    reduced.fit(XR, y)
    probabilities["Reduced calibrated"] = evaluate(
        "reduced_calibrated", reduced, XRt, yt, scores[reduced_best], rows, True)
    joblib.dump(reduced, ARTIFACTS / "reduced.joblib", compress=3)
    plot_calibration(yt, probabilities)

    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "model_comparison.csv", index=False)
    metadata = {
        "seed": SEED, "test_size_groups": .2, "cv_folds": 5,
        "train_rows": len(train), "test_rows": len(test),
        "train_students": int(train.id_student.nunique()),
        "test_students": int(test.id_student.nunique()),
        "best_full": best, "best_reduced": reduced_best,
        "rf_for_explanation": rf_best,
        "cv_scores": scores,
        "selected_parameters": configs[best].named_steps["clf"].get_params(),
        "full_features": FULL, "reduced_features": REDUCED,
        "class_order": list(reduced.classes_),
        "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "pandas_version": pd.__version__
    }
    (ARTIFACTS / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nBANG SO SANH MO HINH:")
    print(table.to_string(index=False))
    dummy_f1 = table.loc[table.model.eq("dummy"), "macro_f1"].iloc[0]
    full_f1 = table.loc[table.model.eq("full_calibrated"), "macro_f1"].iloc[0]
    if full_f1 <= dummy_f1:
        print("CANH BAO: mo hinh day du chua vuot Dummy tren test.")
    print("\nDa hoan thanh huan luyen NV5!", flush=True)
    return table


if __name__ == "__main__":
    path = Path("data/processed/features.parquet")
    if not path.is_file():
        raise SystemExit("Thieu features.parquet. Chay python src/features.py truoc.")
    print("Dang doc du lieu NV3...", flush=True)
    df = pd.read_parquet(path)
    # Gioi han luong de tranh qua tai laptop.
    with threadpool_limits(limits=2):
        run(df)
