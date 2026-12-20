"""NV8 - Giao dien du doan rui ro deadline sinh vien.
Chay tu thu muc goc:
    python -m streamlit run app/streamlit_app.py
Kiem tra 5 ca voi model that:
    python app/streamlit_app.py --self-test
Khong huan luyen lai, khong ghi thong tin ca nhan.
"""
from pathlib import Path
from datetime import date, timedelta
import hashlib
import json
import re
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import deadline_crowding
from src.models import REDUCED, LABELS
from src.risk import StudentDomain, build_risk_table
from src.risk_core import LEVELS

ARTIFACTS = ROOT / "artifacts"
REPORT = ROOT / "report"
FIGURES = ROOT / "figures"
COLUMNS = ["Tên bài", "Môn học", "Ngày hạn", "Trọng số (%)", "Loại bài"]
KINDS = {"Bài nhỏ (CMA)": "CMA", "Bài lớn (TMA)": "TMA"}
AGES = {"Dưới 35 tuổi": "0-35", "35–54 tuổi": "35-55", "Từ 55 tuổi": "55<="}
EDUCATION = {
    "Chưa có bằng chính thức": "No Formal quals",
    "Dưới trình độ A Level": "Lower Than A Level",
    "THPT / tương đương A Level": "A Level or Equivalent",
    "Cao đẳng / đại học": "HE Qualification",
    "Sau đại học": "Post Graduate Qualification",
}
COLORS = {"THẤP": "#27865b", "TRUNG BÌNH": "#b58119",
          "CAO": "#c46221", "NGHIÊM TRỌNG": "#ba3e4b"}
COLOR_BG = {"THẤP": "#d9f2e4", "TRUNG BÌNH": "#fff0bf",
            "CAO": "#ffdfbf", "NGHIÊM TRỌNG": "#fbd7dc"}
MAX_ROWS = 200


def example_deadlines():
    today = date.today()
    return pd.DataFrame([
        ["Bài tập Python", "Lập trình Python", str(today + timedelta(days=7)), 20., "Bài lớn (TMA)"],
        ["Quiz Pandas", "Lập trình Python", str(today + timedelta(days=9)), 10., "Bài nhỏ (CMA)"],
        ["Báo cáo xác suất", "Xác suất thống kê", str(today + timedelta(days=11)), 30., "Bài lớn (TMA)"],
        ["Bài tập cấu trúc dữ liệu", "CTDL & GT", str(today + timedelta(days=24)), 15., "Bài lớn (TMA)"],
    ], columns=COLUMNS)


def blank(value):
    return bool(pd.isna(value)) or (isinstance(value, str) and not value.strip())


def parse_date(value):
    if blank(value):
        raise ValueError("thiếu ngày hạn")
    if isinstance(value, date):
        return value.date() if hasattr(value, "date") else value
    text = str(value).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError("ngày phải có dạng YYYY-MM-DD (ví dụ 2026-12-30)")
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError("ngày không hợp lệ, kiểm tra lại năm/tháng/ngày") from None


def validate_input(raw):
    """Bo dong trong, bao loi ro rang, tra bang chuan hoa."""
    if not set(COLUMNS).issubset(raw.columns):
        raise ValueError("Bảng thiếu cột. Hãy tải lại trang.")
    if len(raw) > MAX_ROWS:
        raise ValueError(f"Chỉ hỗ trợ tối đa {MAX_ROWS} deadline một lần.")
    records, errors = [], []
    for i, (_, row) in enumerate(raw[COLUMNS].iterrows(), start=1):
        if all(blank(v) for v in row):
            continue
        try:
            if blank(row["Tên bài"]) or blank(row["Môn học"]):
                raise ValueError("cần nhập tên bài và môn học")
            due = parse_date(row["Ngày hạn"])
            if blank(row["Trọng số (%)"]):
                raise ValueError("thiếu trọng số (%)")
            weight = float(row["Trọng số (%)"])
            if not np.isfinite(weight) or not 0 <= weight <= 100:
                raise ValueError("trọng số phải là số từ 0 đến 100")
            if row["Loại bài"] not in KINDS:
                raise ValueError("hãy chọn loại bài CMA hoặc TMA")
            records.append({"task": str(row["Tên bài"]).strip(),
                            "module": str(row["Môn học"]).strip(),
                            "due": due, "weight": weight,
                            "assessment_type": KINDS[row["Loại bài"]]})
        except (ValueError, TypeError) as exc:
            errors.append(f"Dòng {i}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    if not records:
        raise ValueError("Hãy nhập ít nhất một deadline.")
    clean = pd.DataFrame(records)
    totals = clean.groupby("module").weight.sum()
    too_high = totals[totals > 100 + 1e-8]
    if not too_high.empty:
        raise ValueError("Tổng trọng số của từng môn không được vượt 100%: " +
                         ", ".join(too_high.index))
    return clean


def build_app_features(clean, profile):
    """Tai su dung ham crowding NV3, tach cung mon va khac mon."""
    clean = clean.reset_index(drop=True).copy()
    days = np.array([d.toordinal() for d in clean.due], dtype=np.int64)
    all_near = deadline_crowding(days, clean.weight.to_numpy())
    same = pd.DataFrame(0., index=clean.index,
                        columns=["crowding_7d", "crowding_14d", "weight_due_7d"])
    for _, group in clean.groupby("module", sort=False):
        idx = group.index.to_numpy()
        subset = deadline_crowding(days[idx], clean.loc[idx, "weight"].to_numpy())
        same.loc[idx, same.columns] = subset[same.columns].to_numpy()
    data = pd.concat([clean, same], axis=1)
    data["other_crowding_7d"] = all_near.crowding_7d - data.crowding_7d
    data["other_crowding_14d"] = all_near.crowding_14d - data.crowding_14d
    for key in ("age_band", "highest_education", "studied_credits",
                "num_of_prev_attempts", "prior_late"):
        data[key] = profile[key]
    X = StudentDomain().build_features(data, reduced=True)
    if list(X.columns) != list(REDUCED):
        raise ValueError("Danh sách đặc trưng không khớp mô hình NV5.")
    return X, data


def load_resources():
    """Chi doc model trong repo, khong tai model tu nguon nguoi dung."""
    paths = [ARTIFACTS / "reduced.joblib", ARTIFACTS / "impact.json",
             ARTIFACTS / "model_metadata.json"]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu artifacts/" + ", artifacts/".join(missing) +
                                ". Kiểm tra kết quả NV5 và NV6.")
    metadata = json.loads(paths[2].read_text(encoding="utf-8"))
    if metadata.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Phiên bản scikit-learn không khớp NV5: cần " +
                         str(metadata.get("sklearn_version")) + ", hiện có " +
                         sklearn.__version__ + ". Hãy dùng venv và requirements đúng lúc huấn luyện.")
    if metadata.get("reduced_features") != list(REDUCED):
        raise ValueError("Đặc trưng của model rút gọn không khớp file models.py.")
    model = joblib.load(paths[0])
    if set(model.classes_) != set(LABELS):
        raise ValueError("Mô hình NV5 không có đủ 3 nhãn.")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != list(REDUCED):
        raise ValueError("Thứ tự đặc trưng không khớp với mô hình đã lưu.")
    impact = json.loads(paths[1].read_text(encoding="utf-8"))
    if impact.get("source") != "train_only":
        raise ValueError("impact.json cần được tạo từ tập train ở NV6.")
    return model, impact


def analyze(raw, profile, model, impact):
    """Ham dung chung cho giao dien va kiem thu, khong sua model."""
    clean = validate_input(raw)
    X, data = build_app_features(clean, profile)
    meta = data[["task", "module", "due", "weight", "assessment_type",
                 "crowding_7d", "crowding_14d", "weight_due_7d",
                 "other_crowding_7d", "other_crowding_14d"]]
    with threadpool_limits(limits=2):
        res = build_risk_table(model, X, meta, impact)
    res["total_crowding_7d"] = res.crowding_7d + res.other_crowding_7d
    res["total_crowding_14d"] = res.crowding_14d + res.other_crowding_14d
    return res.sort_values(["due", "module", "task"]).reset_index(drop=True)


def suggestions(row):
    actions = []
    if row.total_crowding_7d > 0:
        actions.append("Xếp việc theo thứ tự ưu tiên; trao đổi giãn hạn nếu có thể")
    if row.weight >= 20:
        actions.append("Chia bài lớn thành các mốc nhỏ")
    if row.risk_level in ("CAO", "NGHIÊM TRỌNG"):
        actions.append("Bắt đầu trước hạn ít nhất 7 ngày; cân nhắc nhờ hỗ trợ")
    if not actions:
        actions.append("Duy trì lịch học và nhắc việc trước hạn")
    return "; ".join(actions)


def weekly_summary(res):
    result = res.copy()
    result["Tuần bắt đầu"] = result.due.map(lambda x: x - timedelta(days=x.weekday()))
    result["Chồng hạn ±7 ngày"] = result.total_crowding_7d.gt(0)
    result["Rủi ro cao/nghiêm trọng"] = result.risk_level.isin(["CAO", "NGHIÊM TRỌNG"])
    out = (result.groupby("Tuần bắt đầu", as_index=False)
           .agg(**{"Số deadline": ("task", "size"),
                   "Số bài bị chồng hạn": ("Chồng hạn ±7 ngày", "sum"),
                   "Số bài rủi ro cao": ("Rủi ro cao/nghiêm trọng", "sum")}))
    return out


def timeline(res):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    sample = res.head(30)
    fig, ax = plt.subplots(figsize=(10, max(3, min(13, 1.8 + len(sample)*.36))))
    y = np.arange(len(sample))
    for i, row in enumerate(sample.itertuples(index=False)):
        ax.scatter(row.due, i, s=90, color=COLORS[row.risk_level], zorder=3,
                   edgecolor="white", linewidth=.8)
    ax.set_yticks(y, [f"{t} · {m}"[:48] for t, m in zip(sample.task, sample.module)])
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=2, maxticks=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%Y"))
    ax.grid(axis="x", alpha=.23)
    ax.set_xlabel("Hạn nộp")
    ax.legend(handles=[Line2D([0], [0], color=c, marker="o", linestyle="",
                             label=k) for k, c in COLORS.items()],
              loc="upper center", bbox_to_anchor=(.5, 1.17), ncol=2,
              fontsize=8, frameon=False)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    return fig


def fingerprint(raw, profile):
    payload = raw.to_json(orient="split", date_format="iso", force_ascii=False)
    payload += json.dumps(profile, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def show_results(st, result):
    high = result.risk_level.isin(["CAO", "NGHIÊM TRỌNG"])
    cols = st.columns(4)
    cols[0].metric("Deadline", len(result))
    cols[1].metric("Xác suất rủi ro TB", f"{result.p_risk.mean():.1%}")
    cols[2].metric("Cao / nghiêm trọng", int(high.sum()))
    cols[3].metric("Điểm mất TB / bài", f"{result.expected_loss.mean():.2f} đ.%")
    st.caption("Xác suất rủi ro = P(trễ) + P(không nộp). Điểm mất là điểm phần trăm kỳ vọng trong môn, không phải điểm số chắc chắn bị mất.")

    table = result[["task", "module", "due", "weight", "p_ontime", "p_late", "p_missing",
                    "p_risk", "expected_loss", "risk_level", "total_crowding_7d"]].copy()
    table.columns = ["Bài tập", "Môn", "Ngày hạn", "Trọng số (%)", "Đúng hạn", "Trễ",
                     "Không nộp", "Rủi ro", "Điểm mất kỳ vọng", "Mức rủi ro", "Chồng hạn ±7 ngày"]
    style = table.style.format({"Trọng số (%)": "{:.1f}", "Đúng hạn": "{:.1%}",
                               "Trễ": "{:.1%}", "Không nộp": "{:.1%}", "Rủi ro": "{:.1%}",
                               "Điểm mất kỳ vọng": "{:.2f}", "Chồng hạn ±7 ngày": "{:.0f}"})
    style = style.apply(lambda s: [f"background-color: {COLOR_BG[v]}; color: #1b2028; font-weight: bold"
                                   for v in s], subset=["Mức rủi ro"])
    st.subheader("Rủi ro từng deadline")
    st.dataframe(style, width="stretch", hide_index=True)
    st.download_button("Tải bảng kết quả CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="deadline_risk.csv", mime="text/csv")
    st.subheader("Dòng thời gian")
    fig = timeline(result)
    st.pyplot(fig, width="stretch")
    import matplotlib.pyplot as plt
    plt.close(fig)
    if len(result) > 30:
        st.caption("Hiển thị 30 deadline sớm nhất trong biểu đồ. Bảng trên có đầy đủ.")
    st.subheader("Những tuần cần chú ý")
    weeks = weekly_summary(result)
    crowded = weeks.loc[weeks["Số bài bị chồng hạn"] > 0]
    if crowded.empty:
        st.success("Không có deadline nào chồng với deadline khác trong ±7 ngày.")
    else:
        st.warning("Có deadline chồng nhau trong các tuần dưới đây (tính cả bài khác tuần nhưng nằm trong ±7 ngày).")
        st.dataframe(crowded, hide_index=True, width="stretch")
    st.subheader("Gợi ý hành động")
    priority = result.assign(level_order=result.risk_level.map({k:i for i,k in enumerate(LEVELS)}))
    priority = priority.sort_values(["level_order", "expected_loss"], ascending=False)
    for _, row in priority.head(5).iterrows():
        st.markdown(f"**{row.task}** · {row.risk_level}")
        st.write(suggestions(row))
    what_path = REPORT / "what_if.csv"
    if what_path.is_file():
        try:
            w = pd.read_csv(what_path).iloc[0]
            if w.get("n", 0) > 0:
                st.info(f"NV7: kịch bản giảm chồng chéo có P(rủi ro) dự đoán từ "
                        f"{w['before_p']:.1%} đến {w['after_p']:.1%}. "
                        "Các gợi ý chỉ là hỗ trợ lập kế hoạch, không đảm bảo thay đổi lịch sẽ làm giảm rủi ro.")
        except (ValueError, KeyError, IndexError, OSError):
            st.caption("Chưa đọc được báo cáo what-if NV7.")
    st.caption("Có thể sửa ngày trong tab Nhập thông tin, rồi phân tích lại để thử một lịch khác.")


def show_exploration(st):
    st.subheader("Dữ liệu OULAD")
    st.caption("Các biểu đồ đã tạo ở NV4; không phải dữ liệu vừa nhập.")
    pics = [("04_crowding_7d.png", "Tỷ lệ trễ theo mức chồng deadline"),
            ("03_type_weight.png", "Loại bài và trọng số"),
            ("01_status_by_module.png", "Trạng thái nộp bài theo môn"),
            ("08_activity.png", "Hoạt động học tập")]
    columns = st.columns(2)
    for i, (file, title) in enumerate(pics):
        with columns[i % 2]:
            st.markdown(f"**{title}**")
            p = FIGURES / file
            if p.is_file():
                st.image(str(p), width="stretch")
            else:
                st.caption(f"Chưa có figures/{file}. Chạy NV4 hoặc kiểm tra tên ảnh.")


def show_limits(st):
    st.subheader("Giả định và giới hạn")
    st.markdown("""
- Mô hình học từ OULAD, dữ liệu sinh viên Open University (Anh), 2013–2014. Chưa được xác thực tại Việt Nam.
- Dự báo cho thời điểm 7 ngày trước từng hạn. Ứng dụng giả định các thông tin hồ sơ, lịch đã biết và lịch sử nộp bài được nhập theo thời điểm đó.
- Tính chồng hạn ±7 và ±14 ngày giống NV3, loại chính bài đang xét; phân biệt cùng môn và khác môn. Lịch người dùng có thể không phản ánh tất cả deadline.
- Tín chỉ và trình độ học vấn được nhập theo cách quy đổi gần đúng. CMA/TMA là hình thức chấm trong OULAD; bài nhỏ/lớn chỉ là cách quy đổi minh họa, không hoàn toàn tương đương.
- Vì không biết ID bài của OULAD, tác động lấy ước lượng theo loại bài từ tập train NV6, hoặc giá trị chung nếu thiếu.
- Mức rủi ro dựa trên cả xác suất và điểm mất kỳ vọng. Không nhất thiết tăng đơn điệu về tỷ lệ trễ thực tế (NV6).
- Mô hình rút gọn kém mô hình đầy đủ. NV7 cho thấy kết quả thay đổi khi kiểm tra năm/môn mới; không suy ra tác động nhân quả từ what-if.
- Dùng kết quả để tham khảo, không chấm điểm hay đánh giá năng lực sinh viên. Không nhập tên thật, mã sinh viên hoặc thông tin nhạy cảm.
""")
    path = REPORT / "model_comparison.csv"
    if path.is_file():
        try:
            m = pd.read_csv(path)
            short = m.loc[m.model.isin(["full_calibrated", "reduced_calibrated"]),
                          ["model", "macro_f1", "roc_auc", "brier"]]
            if not short.empty:
                st.dataframe(short, hide_index=True)
        except (KeyError, ValueError, OSError):
            pass
    st.markdown("[Nguồn OULAD — Kuzilek và cộng sự (2017)](https://doi.org/10.1038/sdata.2017.171)")


def main():
    import streamlit as st
    st.set_page_config(page_title="Quản lý rủi ro deadline", page_icon="📅", layout="wide")
    st.title("Quản lý rủi ro deadline")
    st.caption("Lập kế hoạch học tập bằng dự báo xác suất và ma trận rủi ro OULAD.")
    # Cache model theo thoi gian sua file, tranh dung artifact cu khi thay model.
    @st.cache_resource(show_spinner="Đang nạp mô hình NV5...")
    def cached_resources(stamps):
        return load_resources()

    tabs = st.tabs(["Nhập thông tin", "Kết quả", "Khám phá dữ liệu OULAD", "Giả định và giới hạn"])
    with tabs[0]:
        st.subheader("Hồ sơ học tập")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.selectbox("Nhóm tuổi", list(AGES))
            edu = st.selectbox("Trình độ học vấn", list(EDUCATION), index=2)
        with col2:
            credits = st.number_input("Số tín chỉ đang học", min_value=0, max_value=360, value=60, step=1)
            attempts = st.number_input("Số lần học lại", min_value=0, max_value=20, value=0, step=1)
        with col3:
            history = st.checkbox("Đã có lịch sử nộp bài", value=True)
            late = st.number_input("Số bài đã nộp trễ trước mốc dự báo", min_value=0, max_value=300,
                                   value=1, step=1, disabled=not history)
        st.caption("Nếu chưa có lịch sử, bỏ dấu chọn. Số tín chỉ và lịch sử cần quy đổi theo ý nghĩa OULAD, không nhập thông tin cá nhân.")
        profile = {"age_band": AGES[age], "highest_education": EDUCATION[edu],
                   "studied_credits": credits, "num_of_prev_attempts": attempts,
                   "prior_late": float(late) if history else np.nan}
        st.subheader("Danh sách deadline")
        st.write("Nhập ngày dạng YYYY-MM-DD; dùng cùng tên môn cho các bài của cùng một môn. Thêm hoặc xóa dòng trực tiếp trong bảng.")
        if "example_table" not in st.session_state:
            st.session_state["example_table"] = example_deadlines()
        raw = st.data_editor(st.session_state["example_table"], num_rows="dynamic",
                             hide_index=True, width="stretch", key="deadline_input",
                             column_config={
                                 "Tên bài": st.column_config.TextColumn("Tên bài", required=True),
                                 "Môn học": st.column_config.TextColumn("Môn học", required=True),
                                 "Ngày hạn": st.column_config.TextColumn("Ngày hạn (YYYY-MM-DD)", required=True),
                                 "Trọng số (%)": st.column_config.NumberColumn("Trọng số (%)", min_value=0.,
                                                                            max_value=100., format="%.1f"),
                                 "Loại bài": st.column_config.SelectboxColumn("Loại bài", options=list(KINDS)),
                             })
        sig = fingerprint(raw, profile)
        if st.button("Phân tích rủi ro", type="primary"):
            st.session_state.pop("result", None)
            st.session_state.pop("result_signature", None)
            try:
                validate_input(raw)
                files = [ARTIFACTS / f for f in ("reduced.joblib", "impact.json", "model_metadata.json")]
                stamps = tuple(p.stat().st_mtime_ns if p.is_file() else None for p in files)
                model, impact = cached_resources(stamps)
                result = analyze(raw, profile, model, impact)
                st.session_state["result"] = result
                st.session_state["result_signature"] = sig
                st.success("Đã phân tích xong. Mở tab Kết quả để xem bảng và dòng thời gian.")
            except (ValueError, FileNotFoundError, OSError, KeyError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Không thể phân tích: {type(exc).__name__}. Kiểm tra model và phiên bản thư viện NV5.")
    with tabs[1]:
        saved = st.session_state.get("result")
        if saved is None:
            st.info("Hãy nhập deadline và nhấn Phân tích rủi ro.")
        elif sig != st.session_state.get("result_signature"):
            st.warning("Bạn đã sửa thông tin. Hãy nhấn Phân tích rủi ro lại để cập nhật.")
        else:
            show_results(st, saved)
    with tabs[2]:
        show_exploration(st)
    with tabs[3]:
        show_limits(st)


def validate_cases(model, impact):
    """5 ca kiem thu loi du lieu + suy luan voi chinh mo hinh NV5."""
    normal = example_deadlines()
    single = normal.iloc[[0]].copy()
    same_day = normal.copy()
    same_day["Ngày hạn"] = normal["Ngày hạn"].iloc[0]
    missing = normal.copy()
    missing.loc[0, "Trọng số (%)"] = np.nan
    bad_date = normal.copy()
    bad_date.loc[0, "Ngày hạn"] = "2026-13-35"
    cases = [("Bình thường", normal, True), ("Một deadline", single, True),
             ("Nhiều deadline cùng ngày", same_day, True),
             ("Thiếu trọng số", missing, False), ("Ngày không hợp lệ", bad_date, False)]
    profile = {"age_band": "0-35", "highest_education": "A Level or Equivalent",
               "studied_credits": 60, "num_of_prev_attempts": 0, "prior_late": 1.}
    rows = []
    for name, raw, valid in cases:
        passed, detail = False, ""
        try:
            if not valid:
                try:
                    validate_input(raw)
                except ValueError as exc:
                    passed, detail = True, str(exc)
                else:
                    detail = "Dữ liệu sai không bị chặn"
            else:
                res = analyze(raw, profile, model, impact)
                assert len(res) == len(raw)
                assert np.allclose(res[["p_ontime", "p_late", "p_missing"]].sum(axis=1), 1.)
                assert res.risk_level.isin(LEVELS).all()
                assert res.expected_loss.ge(0).all()
                if name == "Một deadline":
                    assert res.total_crowding_7d.eq(0).all()
                if name == "Nhiều deadline cùng ngày":
                    assert res.total_crowding_7d.eq(len(raw)-1).all()
                detail, passed = f"{len(res)} dự báo hợp lệ", True
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
        rows.append({"case": name, "expected": "Phân tích" if valid else "Báo lỗi",
                     "result": "PASS" if passed else "FAIL", "detail": detail})
    return pd.DataFrame(rows)


def self_test():
    model, impact = load_resources()
    results = validate_cases(model, impact)
    REPORT.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORT / "app_validation.csv", index=False, encoding="utf-8-sig")
    # ASCII output compatible with Windows consoles.
    for i, r in enumerate(results.itertuples(index=False), start=1):
        print(f"Test {i}: {r.result}")
    if not results.result.eq("PASS").all():
        raise SystemExit("Co ca kiem thu FAIL. Xem report/app_validation.csv.")
    print("5/5 PASS - Da hoan thanh kiem thu logic NV8!")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
