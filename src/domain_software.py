"""NV9: miền quản lý dự án phần mềm, dùng chung risk_core.py.
TAWOS là dự án phần mềm mã nguồn mở; chỉ dự báo trễ tương đối, không phải hạn thật.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

if __package__:
    from .risk_core import RiskDomain, classify, P_THRESHOLDS, IMPACT_THRESHOLDS
else:
    from risk_core import RiskDomain, classify, P_THRESHOLDS, IMPACT_THRESHOLDS

ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL = ["issue_type", "priority", "reporter_id"]
NUMERIC = ["story_point", "description_length", "workload_open", "creation_month", "creation_weekday"]
FEATURES = CATEGORICAL + NUMERIC
LABEL_NORMAL = "NORMAL_RESOLUTION"
LABEL_LATE = "LATE_RESOLUTION"
LABELS = [LABEL_NORMAL, LABEL_LATE]
# Fixed illustrative thresholds in effort-point units, not money.
SOFTWARE_P_THRESHOLDS = tuple(P_THRESHOLDS)
SOFTWARE_IMPACT_THRESHOLDS = tuple(IMPACT_THRESHOLDS)
SEED = 42


class SoftwareDomain(RiskDomain):
    @property
    def name(self):
        return "Dự án phần mềm"

    def load_data(self):
        return pd.read_csv(ROOT / "data" / "processed" / "tawos" / "features.csv",
                           low_memory=False)

    def build_features(self, df):
        return prepare_software_features(df)

    def label(self, df):
        return df["status"].copy()

    def impact(self, df):
        """Điểm rủi ro kỳ vọng = xác suất trễ tương đối × story point."""
        return df["p_risk"] * df["story_point"]

    def mitigation_options(self):
        return [
            {"factor": "workload_open", "action": "Giảm số việc mở cùng lúc nếu khả thi"},
            {"factor": "story_point", "action": "Chia việc lớn thành các nhiệm vụ có thể quản lý"},
            {"factor": "priority", "action": "Trao đổi mức ưu tiên và nguồn lực"},
        ]

    def predict_risk(self, model, frame):
        return score_software(model, frame)


def prepare_software_features(frame):
    """Cùng thứ tự biến cho train và giao diện NV10; biến không biết giữ missing."""
    X = frame.reindex(columns=FEATURES).copy()
    for col in CATEGORICAL:
        X[col] = X[col].map(lambda v: str(v).strip() if pd.notna(v) else np.nan).astype(object)
        X[col] = X[col].replace("", np.nan)
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)
    return X


def software_estimators():
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=800, class_weight="balanced", random_state=SEED),
        "hist": HistGradientBoostingClassifier(random_state=SEED),
    }


def software_pipeline(name):
    # NV5: fit imputer/scaler/encoder only within training data.
    # Limit reporter categories to avoid a huge one-hot matrix.
    num = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="UNKNOWN", keep_empty_features=True)),
                    ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                             max_categories=40, sparse_output=False))])
    prep = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)],
                             sparse_threshold=0)
    return Pipeline([("prep", prep), ("clf", software_estimators()[name])])


def score_software(model, frame, p_thresholds=SOFTWARE_P_THRESHOLDS,
                   impact_thresholds=SOFTWARE_IMPACT_THRESHOLDS):
    out = frame.reset_index(drop=True).copy()
    X = prepare_software_features(out)
    sp = X["story_point"]
    if not sp.between(0.000001, 100).all():
        raise ValueError("Story point phải lớn hơn 0 và không vượt 100.")
    if not X["workload_open"].ge(0).all():
        raise ValueError("Số issue đang mở phải là số không âm.")
    if LABEL_LATE not in list(model.classes_):
        raise ValueError("Model không có nhãn LATE_RESOLUTION.")
    with threadpool_limits(limits=2):
        probs = model.predict_proba(X)
    if not np.allclose(probs.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Xác suất không hợp lệ.")
    out["story_point"] = sp
    out["p_risk"] = probs[:, list(model.classes_).index(LABEL_LATE)]
    out["p_normal"] = 1 - out["p_risk"]
    out["expected_loss"] = SoftwareDomain().impact(out)  # compatible with shared core
    out["risk_score"] = out["expected_loss"]             # effort point, not monetary loss
    if "status" in out:
        out["actual_risk"] = out["status"].eq(LABEL_LATE).astype(int)
    return classify(out, p_thresholds, impact_thresholds)
