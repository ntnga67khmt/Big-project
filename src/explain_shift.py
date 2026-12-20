"""NV7 - Giai thich mo hinh, what-if va kiem tra thay doi phan phoi.
Chay tu thu muc goc: python src/explain_shift.py
Dung lai artifacts NV5/NV6. Chi ghi bao cao tong hop, khong ghi ID sinh vien.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

if __package__:
    from .models import FULL, CAT, LABELS, SEED, split, prepare_features, make_pipeline, estimators, metrics
    from .risk import build_risk_table
    from .risk_core import mitigation
else:
    from models import FULL, CAT, LABELS, SEED, split, prepare_features, make_pipeline, estimators, metrics
    from risk import build_risk_table
    from risk_core import mitigation

ARTIFACTS = Path("artifacts")
REPORT = Path("report")
FIGURES = Path("figures")
# Fixed samples for feasible computation on a laptop.
PERM_SAMPLE = 4000
PDP_SAMPLE = 1000
WHATIF_SAMPLE = 3000
N_REPEATS = 10


def save_csv(data, name):
    data.to_csv(REPORT / name, index=False, encoding="utf-8-sig")


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top(data, col, title, filename, std=None):
    top = data.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top.feature, top[col], color="#366b9a",
            xerr=top[std] if std else None, capsize=3 if std else 0)
    ax.axvline(0, color="#333333", linewidth=.8)
    ax.set(title=title, xlabel="Importance" if not std else "Macro-F1 decrease")
    ax.grid(axis="x", alpha=.2)
    save_plot(fig, filename)


def rf_importance(rf):
    """Cong gop cac cot one-hot va missing indicator ve bien goc."""
    names = rf.named_steps["prep"].get_feature_names_out()
    values = rf.named_steps["clf"].feature_importances_
    totals = {f: 0. for f in FULL}
    explained = sorted(FULL, key=len, reverse=True)
    for name, value in zip(names, values):
        raw = name.split("__", 1)[-1]
        raw = raw.removeprefix("missingindicator_")
        match = next((f for f in explained if raw == f or raw.startswith(f + "_")), None)
        if match is None:
            raise ValueError(f"Khong ghep duoc dac trung RF: {name}")
        totals[match] += float(value)
    assert np.isclose(sum(totals.values()), np.sum(values))
    data = (pd.DataFrame({"feature": list(totals), "importance": list(totals.values())})
            .sort_values("importance", ascending=False).reset_index(drop=True))
    save_csv(data, "rf_importance.csv")
    plot_top(data, "importance", "Random Forest - top 10 original features",
             "rf_importance.png")
    return data


def permutation(full, X, y):
    """Hoan vi cot goc tren mau test, 10 lan/cot; khong tuning tren test."""
    sample = X.sample(n=min(len(X), PERM_SAMPLE), random_state=SEED)
    print(f"Permutation: {len(sample)} dong test, {N_REPEATS} lan/cot...", flush=True)
    result = permutation_importance(full, sample, y.loc[sample.index],
                                    scoring="f1_macro", n_repeats=N_REPEATS,
                                    random_state=SEED, n_jobs=1)
    data = (pd.DataFrame({"feature": X.columns, "mean_importance": result.importances_mean,
                          "std_importance": result.importances_std, "n_test": len(sample),
                          "n_repeats": N_REPEATS})
            .sort_values("mean_importance", ascending=False).reset_index(drop=True))
    save_csv(data, "permutation_importance.csv")
    plot_top(data, "mean_importance", "Full calibrated model - permutation top 10",
             "permutation_importance.png", "std_importance")
    return data


def pdp(full, X, ranking):
    """PDP cho xac suat LATE: 3-4 bien so, gom lich, lich su, hoat dong."""
    sample = X.sample(n=min(len(X), PDP_SAMPLE), random_state=SEED)
    choices = ["crowding_7d", "prior_late", "clicks_14d"] + ranking.feature.tolist()
    selected = []
    for f in choices:
        if f not in CAT and f not in selected and sample[f].dropna().nunique() > 1:
            selected.append(f)
        if len(selected) == 4:
            break
    if not selected:
        raise ValueError("Khong co bien so thay doi de ve PDP.")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, f in zip(axes.flat, selected):
        subset = sample.loc[sample[f].notna()]
        PartialDependenceDisplay.from_estimator(
            full, subset, [f], target="LATE", response_method="predict_proba",
            method="brute", grid_resolution=12, ax=ax)
        ax.set_title(f)
        ax.set_ylabel("Mean predicted P(LATE)")
    for ax in list(axes.flat)[len(selected):]:
        ax.set_visible(False)
    fig.suptitle("Partial dependence - late submission (not causal)")
    save_plot(fig, "pdp.png")
    return selected


def what_if(full, X, test, impact):
    """Giu bai dang xet, gia dinh cac bai cung mon trong +/-7 ngay doi ra ngoai +/-14.
    Cap nhat 3 bien crowding; khong mo phong lai toan bo lich hoc.
    """
    threshold = 2
    eligible = X.loc[X.crowding_7d.ge(threshold)]
    if eligible.empty:
        threshold = 1
        eligible = X.loc[X.crowding_7d.ge(threshold)]
    if eligible.empty:
        result = pd.DataFrame([{"n": 0, "note": "No test rows with crowding_7d > 0"}])
        save_csv(result, "what_if.csv")
        return result
    before_X = eligible.sample(n=min(len(eligible), WHATIF_SAMPLE), random_state=SEED)
    after_X = before_X.copy()
    after_X["crowding_14d"] = (before_X.crowding_14d - before_X.crowding_7d).clip(lower=0)
    after_X["crowding_7d"] = 0.
    after_X["weight_due_7d"] = 0.
    meta = test.loc[before_X.index, ["weight", "assessment_type", "id_assessment"]]
    before = build_risk_table(full, before_X, meta, impact)
    after = build_risk_table(full, after_X, meta, impact)
    row = {"n": len(before), "n_eligible": len(eligible), "min_crowding_7d": threshold,
           "before_crowding_7d": before_X.crowding_7d.mean(), "after_crowding_7d": 0.,
           "before_late": before.p_late.mean(), "after_late": after.p_late.mean(),
           "delta_late": before.p_late.mean() - after.p_late.mean(),
           "before_missing": before.p_missing.mean(), "after_missing": after.p_missing.mean(),
           **mitigation(before, after)}
    data = pd.DataFrame([row])
    save_csv(data, "what_if.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = ["Before", "After"]
    axes[0].bar(labels, [row["before_late"], row["after_late"]], color=["#54748d", "#d99953"], label="Late")
    axes[0].bar(labels, [row["before_missing"], row["after_missing"]],
                bottom=[row["before_late"], row["after_late"]], color="#9b5675", label="Not submitted")
    axes[0].set(ylabel="Mean predicted probability", ylim=(0, 1), title="Risk probability")
    axes[0].legend()
    axes[1].bar(labels, [row["before_loss"], row["after_loss"]], color=["#54748d", "#d99953"])
    axes[1].set(ylabel="Mean expected loss (percentage points)", title="Expected loss")
    save_plot(fig, "what_if.png")
    return data


def shift_case(train, test, name, kind):
    # Drop every source row belonging to a target student.
    overlap = set(train.id_student) & set(test.id_student)
    original_n = len(train)
    train = train.loc[~train.id_student.isin(overlap)]
    row = {"experiment": name, "kind": kind, "train_rows": len(train),
           "test_rows": len(test), "train_students": train.id_student.nunique(),
           "test_students": test.id_student.nunique(),
           "overlap_students_removed": len(overlap),
           "source_rows_removed": original_n - len(train),
           "student_overlap_after": len(set(train.id_student) & set(test.id_student)),
           "macro_f1": np.nan, "roc_auc": np.nan, "pr_auc": np.nan,
           "average_precision": np.nan, "brier": np.nan, "note": ""}
    if (len(train) == 0 or len(test) == 0 or set(train.status.unique()) != set(LABELS)):
        row["note"] = "Skipped: empty split or training labels incomplete"
        return row
    assert row["student_overlap_after"] == 0
    print(f"Shift {name}: train={len(train)}, test={len(test)}", flush=True)
    model = make_pipeline(FULL, estimators()["hist"])
    model.fit(prepare_features(train, FULL), train.status)
    X = prepare_features(test, FULL)
    if test.status.ne("ON_TIME").nunique() == 2:
        row.update(metrics(model, X, test.status))
    else:
        row["macro_f1"] = f1_score(test.status, model.predict(X), labels=LABELS,
                                   average="macro", zero_division=0)
        row["note"] = "Binary risk metrics unavailable: only one observed risk class"
    return row


def distribution_shift(df, train, test):
    """Cung HGB co dinh + tien xu ly fit chi train cho moi thi nghiem."""
    year = df.code_presentation.astype(str).str[:4]
    rows = [shift_case(train, test, "Same distribution (group split)", "baseline"),
            shift_case(df.loc[year.eq("2013")], df.loc[year.eq("2014")],
                       "2013 -> 2014", "time")]
    for module in sorted(df.code_module.dropna().astype(str).unique()):
        mask = df.code_module.astype(str).eq(module)
        rows.append(shift_case(df.loc[~mask], df.loc[mask], module, "module_holdout"))
    data = pd.DataFrame(rows)
    baseline = data.loc[data.kind.eq("baseline"), "macro_f1"].iloc[0]
    data["delta_macro_f1_vs_baseline"] = data.macro_f1 - baseline
    save_csv(data, "distribution_shift.csv")
    valid = data.dropna(subset=["macro_f1"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(valid.experiment, valid.macro_f1,
           color=["#45866f" if k == "baseline" else "#527ca2" for k in valid.kind])
    if np.isfinite(baseline):
        ax.axhline(baseline, linestyle="--", color="#48515b", label="Baseline")
        ax.legend()
    ax.set(ylabel="Macro-F1 (3 labels)", ylim=(0, 1), title="Distribution shift - fixed HGB")
    ax.tick_params(axis="x", rotation=30)
    save_plot(fig, "distribution_shift.png")
    return data


def comparison(ranking):
    """Doi chieu theo khai niem, khong coi OULAD co cung bien voi Imhof."""
    descriptions = [
        ("First click relative to deadline", "active_days_14d, clicks_14d",
         "OULAD has general learning activity, not task-specific first click"),
        ("Click count", "clicks_14d, clicks_total",
         "Related proxy; activity window and click unit differ"),
        ("Deadline type", "assessment_type, deadline_day",
         "Assessment type/date are not the same as deadline type"),
    ]
    ranks = {f: (i + 1, ranking.iloc[i].mean_importance)
             for i, f in enumerate(ranking.feature)}
    rows = []
    for concept, proxies, note in descriptions:
        for f in proxies.split(", "):
            rank, imp = ranks[f]
            rows.append({"imhof_concept": concept, "oulad_proxy": f,
                         "permutation_rank": rank, "mean_importance": imp, "limitation": note})
    save_csv(pd.DataFrame(rows), "imhof_comparison.csv")


def notes(rf, perm, selected, what, shift):
    lines = [
        "# NV7 - Giải thích mô hình, mô phỏng và kiểm tra phân phối",
        "",
        "## Đặc trưng quan trọng",
        "RF (tổng độ quan trọng impurity của one-hot và chỉ báo thiếu): " +
        ", ".join(rf.feature.head(10)) + ".",
        "Permutation trên mô hình đầy đủ đã hiệu chỉnh: " +
        ", ".join(perm.feature.head(10)) + ".",
        f"Mẫu test cố định: {int(perm.n_test.iloc[0])} dòng, 10 lần hoán vị mỗi biến, seed={SEED}.",
        "Hai phương pháp dùng hai mô hình khác nhau; độ quan trọng không đồng nghĩa tác động nhân quả. "
        "Biến tương quan, nhiều giá trị hoặc phép hoán vị tạo tổ hợp không thực tế có thể ảnh hưởng thứ hạng.",
        "PDP P(LATE): " + ", ".join(selected) + ". PDP dùng mẫu tối đa 1000 dòng, loại giá trị thiếu "
        "của biến đang vẽ; không suy diễn hướng nhân quả.",
        "",
        "## Đối chiếu Imhof và cộng sự (2022)",
        "Christof Imhof et al., Prediction of Dilatory Behavior in eLearning: A Comparison of Multiple Machine Learning Models. "
        "https://arxiv.org/abs/2206.15079",
        "Các yếu tố theo đặc tả: thời điểm click đầu tiên so với deadline, số click và loại deadline. "
        "OULAD không tái tạo đúng biến click đầu tiên theo từng bài và loại deadline. "
        "Bảng imhof_comparison.csv chỉ đối chiếu các biến tương tự, không so sánh trực tiếp thứ hạng giữa hai nghiên cứu.",
        "",
        "## What-if",
        "Giả định những bài cùng môn trong ±7 ngày được dịch ra ngoài ±14 ngày quanh bài đang xét; "
        "giữ deadline, lịch sử và hoạt động của bài đang xét, chỉ sửa crowding_7d, crowding_14d, weight_due_7d. "
        "Không tái tính toàn bộ lịch và các ràng buộc khác. Đây là kiểm tra độ nhạy của dự đoán, không phải bằng chứng đổi lịch sẽ làm giảm rủi ro thật.",
    ]
    w = what.iloc[0]
    if w["n"] > 0:
        lines += [f"Mẫu: {int(w['n'])} dòng có crowding_7d ≥ {int(w['min_crowding_7d'])}.",
                  f"P(LATE): {w['before_late']:.4f} → {w['after_late']:.4f}; "
                  f"P(risk): {w['before_p']:.4f} → {w['after_p']:.4f}; "
                  f"expected loss: {w['before_loss']:.4f} → {w['after_loss']:.4f} điểm phần trăm. "
                  "Delta dương nghĩa là dự báo giảm, delta âm nghĩa là tăng."]
    else:
        lines += ["Không có trường hợp đủ điều kiện mô phỏng."]
    lines += ["", "## Distribution shift",
              "So sánh HGB mặc định chưa hiệu chỉnh, cùng 26 biến và tiền xử lý, "
              "fit riêng trong train ở từng thí nghiệm. Baseline là group split NV5; "
              "2013→2014 và từng môn giữ lại toàn bộ miền đích, loại sinh viên trùng khỏi train. "
              "Không tinh chỉnh tham số trên test. Lựa chọn họ mô hình HGB xuất phát từ NV5; "
              "đây không phải kiểm thử ngoại bộ độc lập hoàn toàn với quá trình lựa chọn kiến trúc.",
              "",
              "| Thí nghiệm | Macro-F1 | Chênh so với baseline |",
              "|---|---:|---:|"]
    for _, r in shift.iterrows():
        lines += [f"| {r.experiment} | {r.macro_f1:.4f} | {r.delta_macro_f1_vs_baseline:+.4f} |"]
    lines += ["", "Chênh lệch âm là giảm hiệu năng; có thể do khác môn, năm, phân bố nhãn "
              "và quy mô tập train sau khi loại trùng sinh viên. Không khẳng định nguyên nhân chỉ từ bảng này.",
              "", "## Hạn chế và áp dụng ở Việt Nam",
              "OULAD là dữ liệu đại học trực tuyến tại Anh (2013–2014). Tương quan và lịch học không nhất thiết "
              "đại diện cho sinh viên Việt Nam. Cần dữ liệu địa phương, xác thực temporal/group split, "
              "kiểm tra hiệu chỉnh và công bằng trước khi áp dụng. Dự báo để hỗ trợ, không dùng để trừng phạt."]
    (REPORT / "explain_shift_notes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(df, full, rf, impact, train, test):
    for folder in (FIGURES, REPORT):
        folder.mkdir(parents=True, exist_ok=True)
    # Ensure stable unique indices for paired what-if and permutation rows.
    test = test.reset_index(drop=True)
    X = prepare_features(test, FULL)
    print("1/5 RF feature_importances_", flush=True)
    rf_data = rf_importance(rf)
    print("2/5 Permutation importance", flush=True)
    perm_data = permutation(full, X, test.status)
    print("3/5 Partial dependence", flush=True)
    selected = pdp(full, X, perm_data)
    print("4/5 What-if crowding", flush=True)
    what = what_if(full, X, test, impact)
    print("5/5 Distribution shift (co the mat nhieu phut)", flush=True)
    shift = distribution_shift(df, train, test)
    comparison(perm_data)
    notes(rf_data, perm_data, selected, what, shift)
    print("\nTOP 10 PERMUTATION IMPORTANCE:\n", perm_data.head(10).to_string(index=False))
    print("\nWHAT-IF:\n", what.to_string(index=False))
    print("\nDISTRIBUTION SHIFT:\n", shift[["experiment", "macro_f1",
          "delta_macro_f1_vs_baseline", "student_overlap_after"]].to_string(index=False))
    print("\nDa hoan thanh NV7!", flush=True)


def main():
    required = [Path("data/processed/features.parquet"),
                ARTIFACTS / "full.joblib", ARTIFACTS / "rf.joblib",
                ARTIFACTS / "impact.json", ARTIFACTS / "model_metadata.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Thieu file: " + ", ".join(missing) +
                         ". Kiem tra dang dung thu muc goc va da chay NV3, NV5, NV6.")
    metadata = json.loads(required[4].read_text(encoding="utf-8"))
    if metadata.get("sklearn_version") != sklearn.__version__:
        raise SystemExit("Phien ban sklearn khac NV5. Dung lai venv cu, khong tu dong cai lai.")
    if metadata.get("full_features") != FULL or metadata.get("seed") != SEED:
        raise SystemExit("Dac trung/seed khac NV5. Kiem tra models.py.")
    if metadata.get("best_full") != "hist":
        raise SystemExit("NV7 nay duoc cau hinh cho HGB (hist) da chon o NV5.")
    print("Dang doc du lieu NV3 va model NV5...", flush=True)
    df = pd.read_parquet(required[0])
    train, test = split(df)
    if (len(train) != metadata["train_rows"] or len(test) != metadata["test_rows"] or
            train.id_student.nunique() != metadata["train_students"] or
            test.id_student.nunique() != metadata["test_students"]):
        raise SystemExit("Train/test khong khop NV5. Kiem tra features.parquet.")
    full = joblib.load(required[1])
    rf = joblib.load(required[2])
    impact = json.loads(required[3].read_text(encoding="utf-8"))
    if impact.get("source") != "train_only":
        raise SystemExit("impact.json phai duoc tinh tu train NV6.")
    with threadpool_limits(limits=2):
        run(df, full, rf, impact, train, test)


if __name__ == "__main__":
    main()
