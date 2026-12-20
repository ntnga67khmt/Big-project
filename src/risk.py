"""NV6: Cham diem rui ro sinh vien tu mo hinh NV5.
Chay tai thu muc goc: python src/risk.py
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
from threadpoolctl import threadpool_limits

if __package__:
    from .models import split, prepare_features, FULL, REDUCED
    from .risk_core import (RiskDomain, expected_loss, risk_level, classify,
        summarize, summarize_week, risk_matrix, MATRIX, BANDS, LEVELS,
        P_THRESHOLDS, IMPACT_THRESHOLDS)
else:
    from models import split, prepare_features, FULL, REDUCED
    from risk_core import (RiskDomain, expected_loss, risk_level, classify,
        summarize, summarize_week, risk_matrix, MATRIX, BANDS, LEVELS,
        P_THRESHOLDS, IMPACT_THRESHOLDS)

ARTIFACTS = Path("artifacts")
REPORT = Path("report")
FIGURES = Path("figures")
DATA = Path("data/processed")


def assessment_key(value):
    """ID trong OULAD la so nguyen; ung dung co the khong co ID."""
    if pd.isna(value):
        return ""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return str(int(value)) if float(value).is_integer() else str(value)
    return str(value)


def _estimate(group, fallback):
    """Uoc luong diem trung binh va chenhlech; chi goi voi train."""
    score = pd.to_numeric(group.score, errors="coerce")
    valid = score.between(0, 100)
    on = score[valid & group.status.eq("ON_TIME")]
    late = score[valid & group.status.eq("LATE")]
    mean_on = float(on.mean()) if len(on) else fallback["mean_ontime_score"]
    penalty = max(0., float(on.mean()-late.mean())) if len(on) and len(late) else fallback["late_penalty"]
    return {"mean_ontime_score": mean_on, "mean_ontime": mean_on,
            "late_penalty": penalty, "n_ontime": len(on), "n_late": len(late)}


def fit_impact(train):
    """Tinh tac dong tu train: bai cu the -> loai bai -> toan bo."""
    scores = pd.to_numeric(train.score, errors="coerce")
    on = scores[scores.between(0, 100) & train.status.eq("ON_TIME")]
    if on.empty:
        raise ValueError("Train khong co diem ON_TIME hop le.")
    late = scores[scores.between(0, 100) & train.status.eq("LATE")]
    fallback = {"mean_ontime_score": float(on.mean()),
                "late_penalty": max(0., float(on.mean()-late.mean())) if len(late) else 0.}
    global_est = _estimate(train, fallback)
    types = {str(k): _estimate(g, global_est) for k, g in
             train.groupby("assessment_type", observed=True)}
    assessments = {}
    for aid, group in train.groupby("id_assessment", observed=True):
        kind = str(group.assessment_type.iloc[0])
        assessments[assessment_key(aid)] = _estimate(group, types.get(kind, global_est))
    return {"global": global_est, "type": types, "assessment": assessments,
            "p_thresholds": list(P_THRESHOLDS),
            "impact_thresholds": list(IMPACT_THRESHOLDS),
            "source": "train_only", "fallback": "assessment -> type -> global",
            "note": "Score differences are associations; not causal penalties."}


def impact_estimates(meta, impact_data):
    """Lay thong so tac dong phu hop, khong lay diem thuc te tu test."""
    records = []
    for _, row in meta.iterrows():
        key = assessment_key(row.get("id_assessment"))
        kind = str(row.get("assessment_type", ""))
        if key in impact_data["assessment"]:
            r, source = impact_data["assessment"][key], "assessment"
        elif kind in impact_data["type"]:
            r, source = impact_data["type"][kind], "type"
        else:
            r, source = impact_data["global"], "global"
        records.append((r["mean_ontime_score"], r["late_penalty"], source))
    return pd.DataFrame(records, columns=["mean_ontime_score", "late_penalty",
                                         "impact_source"])


class StudentDomain(RiskDomain):
    """Du lieu sinh vien sau NV3, dung mo hinh NV5."""
    @property
    def name(self):
        return "Sinh vien"

    def load_data(self):
        return pd.read_parquet(DATA / "features.parquet")

    def build_features(self, df, reduced=False):
        return prepare_features(df, REDUCED if reduced else FULL)

    def label(self, df):
        return df["status"].copy()

    def impact(self, df):
        return expected_loss(df.weight, df.p_missing, df.p_late,
                             df.mean_ontime_score, df.late_penalty)

    def mitigation_options(self):
        return [
            {"factor": "crowding_7d", "action": "Giam chong deadline, trao doi doi han"},
            {"factor": "clicks_14d", "action": "Bat dau som va nhac viec truoc han"},
            {"factor": "weight", "action": "Tach bai lon thanh nhieu moc cong viec"},
            {"factor": "prior_late", "action": "Ho tro sinh vien co lich su tre"}
        ]


def build_risk_table(model, X_test, meta, impact_data=None):
    """Xac suat 3 lop + diem mat ky vong + ma tran rui ro.
    Meta co weight, assessment_type va id_assessment neu co.
    """
    if impact_data is None:
        impact_data = json.loads((ARTIFACTS / "impact.json").read_text(encoding="utf-8"))
    if len(X_test) != len(meta):
        raise ValueError("X va meta phai co cung so dong.")
    if not X_test.index.equals(meta.index):
        raise ValueError("X va meta phai cung index va thu tu.")
    if not meta.weight.between(0, 100).all():
        raise ValueError("Trong so phai tu 0 den 100.")
    out = meta.reset_index(drop=True).copy()
    probs = model.predict_proba(X_test)
    classes = list(model.classes_)
    out["p_ontime"] = probs[:, classes.index("ON_TIME")]
    out["p_late"] = probs[:, classes.index("LATE")]
    out["p_missing"] = probs[:, classes.index("NOT_SUBMITTED")]
    if not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("Tong xac suat khong bang 1.")
    out["p_risk"] = (out.p_late + out.p_missing).clip(0, 1)
    details = impact_estimates(out, impact_data)
    out = pd.concat([out, details], axis=1)
    out["expected_loss"] = StudentDomain().impact(out)
    return classify(out, impact_data.get("p_thresholds", P_THRESHOLDS),
                    impact_data.get("impact_thresholds", IMPACT_THRESHOLDS))


def plot_matrix(matrix):
    """Heatmap: mau la muc do rui ro, so la so cap sinh vien - bai."""
    colors = ["#d5ecd5", "#f4e3a4", "#f6b77f", "#e58a8a"]
    from matplotlib.colors import ListedColormap
    severity = np.array([[LEVELS.index(MATRIX[(p, i)]) for i in BANDS] for p in BANDS])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(severity, cmap=ListedColormap(colors), vmin=0, vmax=3)
    for r, p in enumerate(BANDS):
        for c, i in enumerate(BANDS):
            ax.text(c, r, f"{matrix.loc[p, i]:,}\n{['LOW','MEDIUM','HIGH','CRITICAL'][severity[r,c]]}",
                    ha="center", va="center", fontsize=11, color="#222222")
    ax.set_xticks(range(3), ["Low", "Medium", "High"])
    ax.set_yticks(range(3), ["Low", "Medium", "High"])
    ax.invert_yaxis()
    ax.set(xlabel="Expected loss level", ylabel="Risk probability level",
           title="Risk matrix - held-out students")
    fig.tight_layout()
    fig.savefig(FIGURES / "risk_matrix.png", dpi=160)
    plt.close(fig)


def validate_risk(out):
    """Doi chieu ty le tre/khong nop that theo muc rui ro du doan."""
    check = summarize(out, "risk_level").set_index("risk_level").reindex(LEVELS)
    check["n"] = check["n"].fillna(0).astype(int)
    check.to_csv(REPORT / "risk_validation.csv", encoding="utf-8-sig")
    present = check.loc[check.n > 0]
    monotone = len(present) >= 2 and present.actual_rate.is_monotonic_increasing
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(4)
    ax.bar(x, check.actual_rate*100, color=["#6ca66c", "#d9b343", "#e59146", "#c94c51"])
    ax.set(xticks=x, xticklabels=["Low","Medium","High","Critical"],
           ylabel="Actual late or missing (%)", ylim=(0, 110),
           title="Risk-level validation (test)")
    for i, (_, row) in enumerate(check.iterrows()):
        if row.n > 0:
            ax.text(i, row.actual_rate*100+1, f"{row.actual_rate:.1%}\nn={int(row.n):,}",
                    ha="center", fontsize=9)
        else:
            ax.text(i, 2, "No cases", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "risk_validation.png", dpi=160)
    plt.close(fig)
    # Xac suat rieng cung duoc kiem tra vi ma tran con phu thuoc tac dong.
    prob = summarize(out, "p_level").set_index("p_level").reindex(BANDS)
    prob.to_csv(REPORT / "risk_probability_validation.csv", encoding="utf-8-sig")
    return check, monotone


def run(df, model, train, test):
    """Dung lai split NV5 va khong huan luyen lai model."""
    for path in (ARTIFACTS, REPORT, FIGURES, DATA):
        path.mkdir(parents=True, exist_ok=True)
    impact_data = fit_impact(train)
    (ARTIFACTS / "impact.json").write_text(json.dumps(impact_data, indent=2), encoding="utf-8")

    domain = StudentDomain()
    X_test = domain.build_features(test)
    cols = ["id_student", "id_assessment", "code_module", "code_presentation",
            "assessment_type", "age_band", "deadline_day", "weight", "status"]
    out = build_risk_table(model, X_test, test[cols], impact_data)
    out["actual_risk"] = out.status.ne("ON_TIME").astype(int)
    # File chi tiet co ID sinh vien: chi luu local trong thu muc da gitignore.
    out.to_parquet(DATA / "risk_table.parquet", index=False)
    matrix = risk_matrix(out)
    assert matrix.to_numpy().sum() == len(test)
    matrix.to_csv(REPORT / "risk_matrix_counts.csv", encoding="utf-8-sig")
    plot_matrix(matrix)

    for col in ["code_module", "age_band", "assessment_type"]:
        summarize(out, col).to_csv(REPORT / f"risk_by_{col}.csv", index=False,
                                 encoding="utf-8-sig")
    top = summarize(out, ["code_module", "code_presentation", "id_assessment", "assessment_type"])
    top.nlargest(10, "mean_loss").to_csv(REPORT / "top10_risk.csv", index=False,
                                        encoding="utf-8-sig")
    # Tuan tuong doi trong tung dot hoc, khong phai ngay lich that.
    out["week"] = np.floor(out["deadline_day"]/7).astype(int)+1
    summarize_week(out, group=["code_module","code_presentation"]).to_csv(
        REPORT / "risk_by_week.csv", index=False, encoding="utf-8-sig")
    check, monotone = validate_risk(out)
    pd.DataFrame(domain.mitigation_options()).to_csv(
        REPORT / "mitigation_options.csv", index=False, encoding="utf-8-sig")
    notes = [
        "# NV6 - Cham diem rui ro",
        f"- So dong train: {len(train):,}; test: {len(test):,}.",
        f"- Ty le LATE/NOT_SUBMITTED thuc te: {out.actual_risk.mean():.2%}.",
        f"- Xac suat rui ro trung binh: {out.p_risk.mean():.2%}.",
        f"- Diem mat ky vong trung binh moi bai: {out.expected_loss.mean():.3f}.",
        "- Nguong p_risk: 0.20 va 0.50 (moc 1/5 va 1/2). Nguong E: 1 va 3 diem phan tram.",
        "- Nguong co dinh, de giai thich va dung thong nhat tren giao dien; khong chon theo test.",
        "- E la diem phan tram cua diem hoc phan. Tong qua nhieu bai/sinh vien chi la thong ke tong hop.",
        "- Chech lech diem ON_TIME va LATE uoc luong tu train, chan am ve 0; neu thieu dung thong ke loai bai/toan bo. Khong suy ra nhan qua.",
        "- Top 10 xep theo E trung binh moi bai danh gia, khong cong khai ID sinh vien.",
        "- Kiem chung ty le thuc te tang dan theo cac muc co du lieu: " + ("DAT" if monotone else "CHUA DAT; can danh gia lai, khong sua nguong theo test."),
        "- Ma tran phoi hop ca xac suat va tac dong nen ty le thuc te khong nhat thiet tang deu; doi chieu them risk_probability_validation.csv.",
        "- Xem risk_validation.csv de kiem tra n va ty le moi nhom; nhom rong khong the kiem chung.",
        "- OULAD khong dai dien cho sinh vien Viet Nam."
    ]
    (REPORT / "risk_notes.md").write_text("\n".join(notes)+"\n", encoding="utf-8")
    print("\nMA TRAN RUI RO:")
    print(matrix)
    print("\nKIEM CHUNG:")
    print(check.to_string())
    print("Actual risk increases by level:", monotone)
    print("\nDa hoan thanh phan tich rui ro NV6!")
    return out


if __name__ == "__main__":
    required = [DATA / "features.parquet", ARTIFACTS / "full.joblib",
                ARTIFACTS / "model_metadata.json"]
    for path in required:
        if not path.is_file():
            raise SystemExit(f"Thieu {path}. Kiem tra NV3 va NV5.")
    metadata = json.loads(required[2].read_text(encoding="utf-8"))
    if metadata["sklearn_version"] != sklearn.__version__:
        raise SystemExit("Phien ban scikit-learn khac NV5; dung dung venv da huan luyen.")
    print("Dang doc du lieu NV3 va mo hinh NV5...", flush=True)
    df = StudentDomain().load_data()
    train, test = split(df)
    if (len(train) != metadata["train_rows"] or len(test) != metadata["test_rows"]
            or list(metadata["full_features"]) != FULL):
        raise SystemExit("Du lieu/feature khong khop NV5. Khong dung test sai.")
    with threadpool_limits(limits=2):
        model = joblib.load(required[1])
        run(df, model, train, test)
