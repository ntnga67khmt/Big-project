"""NV10 - Giao dien rui ro da linh vuc: OULAD va TAWOS.
Chay tu thu muc goc:
    python -m streamlit run app/streamlit_app.py
Kiem tra ca hai linh vuc voi model da luu:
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
from src.risk_core import LEVELS, BANDS, MATRIX, risk_matrix, mitigation
from src.domain_software import (SoftwareDomain, FEATURES as SOFTWARE_FEATURES,
                                 LABELS as SOFTWARE_LABELS, SOFTWARE_P_THRESHOLDS,
                                 SOFTWARE_IMPACT_THRESHOLDS)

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


def fingerprint(raw, profile):
    payload = raw.to_json(orient="split", date_format="iso", force_ascii=False)
    payload += json.dumps(profile, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def show_results(st, result):
    render_kpis(st, result, "Deadline", "Điểm mất TB / bài", "đ.%")
    st.caption("Xác suất rủi ro = P(trễ) + P(không nộp). Điểm mất là điểm phần trăm kỳ vọng trong môn, không phải điểm số chắc chắn bị mất.")

    overview(st,result,"student")
    selected=filter_table(st,result,"student")
    table = selected[["task", "module", "due", "weight", "p_ontime", "p_late", "p_missing",
                    "p_risk", "expected_loss", "risk_level", "total_crowding_7d"]].copy()
    table.columns = ["Bài tập", "Môn", "Ngày hạn", "Trọng số (%)", "Đúng hạn", "Trễ",
                     "Không nộp", "Rủi ro", "Điểm mất kỳ vọng", "Mức rủi ro", "Chồng hạn ±7 ngày"]
    st.subheader("Chi tiết từng bài")
    render_table(st, table, {"Trọng số (%)": "{:.1f}", "Đúng hạn": "{:.1%}",
                             "Trễ": "{:.1%}", "Không nộp": "{:.1%}", "Rủi ro": "{:.1%}",
                             "Điểm mất kỳ vọng": "{:.2f}", "Chồng hạn ±7 ngày": "{:.0f}"},
                 "deadline_risk.csv")
    render_matrix(st, result)
    with st.expander("Dòng thời gian theo hạn nộp"):
        dates=result[["task","module","due","risk_level"]].copy()
        dates["due"]=dates.due.map(lambda d:d.isoformat())
        dates["name"]=[f"{i}. {r.task} · {r.module}" for i,r in enumerate(dates.itertuples(),1)]
        st.vega_lite_chart(dates,{"height":max(105,28*len(dates)), "mark":{"type":"point","filled":True,"size":120},
            "encoding":{"x":{"field":"due","type":"temporal","title":"Hạn nộp","axis":{"format":"%d/%m/%Y"}},
            "y":{"field":"name","type":"nominal","sort":None,"title":None,"axis":{"labelLimit":190}},
            "color":{"field":"risk_level","type":"nominal","scale":{"domain":LEVELS,"range":list(COLORS.values())},"legend":None},
            "tooltip":[{"field":a,"type":"nominal","title":b} for a,b in [("name","Bài"),("due","Hạn"),("risk_level","Mức")]]}},width="stretch")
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


def student_page(st):
    st.caption("Lập kế hoạch học tập bằng dự báo xác suất và ma trận rủi ro OULAD.")
    # Cache model theo thoi gian sua file, tranh dung artifact cu khi thay model.
    @st.cache_resource(show_spinner="Đang nạp mô hình NV5...")
    def cached_resources(stamps):
        return load_resources()

    tabs = st.tabs(["Nhập thông tin", "Kết quả", "Khám phá dữ liệu OULAD", "Giả định và giới hạn"])
    with tabs[0]:
        st.subheader("Hồ sơ học tập")
        prev = st.session_state.get("saved_profile", {})
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.selectbox("Nhóm tuổi", list(AGES), index=list(AGES).index(prev.get("prof0",list(AGES)[0])), key="prof0")
            edu = st.selectbox("Trình độ học vấn", list(EDUCATION), index=list(EDUCATION).index(prev.get("prof1",list(EDUCATION)[2])), key="prof1")
        with col2:
            credits = st.number_input("Số tín chỉ đang học", min_value=0, max_value=360, value=prev.get("prof2",60), step=1, key="prof2")
            attempts = st.number_input("Số lần học lại", min_value=prev.get("prof3",0), max_value=20, value=prev.get("prof3",0), step=1, key="prof3")
        with col3:
            history = st.checkbox("Đã có lịch sử nộp bài", value=prev.get("prof4",True), key="prof4")
            late = st.number_input("Số bài đã nộp trễ trước mốc dự báo", min_value=0, max_value=300,
                                   value=prev.get("prof5",1), step=1, disabled=not history, key="prof5")
        st.caption("Nếu chưa có lịch sử, bỏ dấu chọn. Số tín chỉ và lịch sử cần quy đổi theo ý nghĩa OULAD, không nhập thông tin cá nhân.")
        st.session_state["saved_profile"]={f"prof{i}":st.session_state[f"prof{i}"] for i in range(6)}
        profile = {"age_band": AGES[age], "highest_education": EDUCATION[edu],
                   "studied_credits": credits, "num_of_prev_attempts": attempts,
                   "prior_late": float(late) if history else np.nan}
        st.subheader("Danh sách bài tập")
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
        st.session_state["student_draft"]=raw.copy()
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
                st.success("Đã phân tích xong. Mở tab Kết quả để xem biểu đồ và lịch theo tháng.")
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



# Shared UI components. The two RiskDomain implementations share risk_core,
# but the meanings of probability and impact are specific to each domain.
def render_kpis(st, result, count_label, impact_label, unit):
    high = result.risk_level.isin(["CAO", "NGHIÊM TRỌNG"])
    values = [(count_label, str(len(result)), "#66d6c0"),
              ("Xác suất rủi ro TB", f"{result.p_risk.mean():.1%}", "#8cbcff"),
              ("Cao / nghiêm trọng", str(int(high.sum())), "#ff9c96"),
              (impact_label, f"{result.expected_loss.mean():.2f} {unit}", "#ffd38e")]
    st.markdown('<div class="summary-grid">' + ''.join(
        f'<div style="border-top:3px solid {color}"><span>{label}</span><strong>{value}</strong></div>'
        for label, value, color in values) + '</div>', unsafe_allow_html=True)


def overview(st, result, key):
    import calendar
    from html import escape
    ranked = result.assign(order=result.risk_level.map(dict(zip(LEVELS,range(4))))).sort_values(
        ["order","expected_loss"],ascending=False)
    with st.container(border=True):
        st.subheader("Công việc cần ưu tiên")
        st.caption("Xếp theo mức rủi ro, sau đó theo tác động kỳ vọng. Độ dài thanh thể hiện xác suất. Bấm vào từng dòng để xem chi tiết.")
        unit = "điểm phần trăm" if key == "student" else "SP"
        rows = ["""<style>
        .risk-list{display:grid;gap:6px;width:100%;min-width:0}
        .risk-list details{border-bottom:1px solid #8996aa40;padding:10px 0;min-width:0}
        .risk-list summary{cursor:pointer;display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:8px 14px;list-style:none}
        .risk-list summary::-webkit-details-marker{display:none}
        .risk-list summary:hover .risk-title{text-decoration:underline}
        .risk-list .risk-title{font-size:1rem;font-weight:600;overflow-wrap:anywhere;min-width:0}
        .risk-list .risk-title:before{content:"▸ ";opacity:.7}
        .risk-list details[open] .risk-title:before{content:"▾ "}
        .risk-list .risk-tag{padding:3px 10px;border-radius:7px;font-size:.82rem;font-weight:650;color:#182637}
        .risk-list .risk-track{height:12px;background:#8899ad36;border-radius:6px;overflow:hidden}
        .risk-list .risk-fill{display:block;height:100%;border-radius:6px}
        .risk-list .risk-value{font-variant-numeric:tabular-nums;text-align:right;font-weight:650}
        .risk-list .risk-detail{font-size:.92rem;padding:6px 0;opacity:.9;overflow-wrap:anywhere}
        @media(max-width:520px){.risk-list .risk-title{grid-column:1/-1}.risk-list .risk-tag{justify-self:start;grid-row:2}.risk-list .risk-track{grid-column:1/-1;grid-row:3}.risk-list .risk-value{grid-row:2;grid-column:2}}
        </style><div class="risk-list">"""]
        for i, item in enumerate(ranked.head(10).itertuples(index=False), 1):
            due = item.due.strftime("%d/%m/%Y") if pd.notna(item.due) else "Chưa đặt"
            level = item.risk_level
            title = escape(str(item.task))
            category = escape(str(item.module if key=="student" else item.issue_type))
            pct = float(item.p_risk)*100
            rows.append(f"""<details><summary>
            <span class="risk-title">{i}. {title}</span>
            <span class="risk-tag" style="background:{COLOR_BG[level]}">{level.capitalize()}</span>
            <span class="risk-track"><span class="risk-fill" style="width:{pct:.6f}%;background:{COLORS[level]}"></span></span>
            <span class="risk-value">{pct:.1f}%</span></summary>
            <div class="risk-detail">{category} · Hạn {due} · Xác suất {pct:.3f}% · Tác động {item.expected_loss:.2f} {unit}</div></details>""")
        st.html("".join(rows)+"</div>")
        if len(ranked)>10:
            st.caption("Biểu đồ hiển thị 10 việc ưu tiên nhất. Bảng bên dưới có đầy đủ công việc.")
    dated = ranked[ranked.due.notna()]
    if dated.empty:
        st.info("Thêm hạn dự kiến trong bảng nhập để xem lịch.")
        return
    with st.expander("Lịch theo tháng", expanded=key=="student"):
        months = sorted({(d.year,d.month) for d in dated.due})
        year, month = st.selectbox("Tháng có hạn", months, format_func=lambda v:f"{v[1]:02d}/{v[0]}",
                                   key=key+"_month")
        parts = ['<div class="month-grid">']+[f'<b>{w}</b>' for w in ("T2","T3","T4","T5","T6","T7","CN")]
        by_day = {d:g for d,g in dated.groupby("due")}
        for week in calendar.Calendar().monthdayscalendar(year,month):
            for day in week:
                if not day:
                    parts.append('<div class="off"></div>')
                    continue
                d = date(year,month,day)
                parts.append(f'<div><b>{day}</b>')
                if d in by_day:
                    group=by_day[d]
                    for row in group.head(2).itertuples():
                        tip = escape(str(row.task)+" · "+row.risk_level,quote=True)
                        parts.append(f'<span title="{tip}" style="background:{COLOR_BG[row.risk_level]}">{escape(str(row.task))}</span>')
                    if len(group)>2:
                        parts.append(f'<small>+{len(group)-2} việc</small>')
                parts.append('</div>')
        st.markdown(''.join(parts)+'</div>',unsafe_allow_html=True)
        if len(dated)<len(result):
            st.caption(f"{len(result)-len(dated)} việc chưa có hạn dự kiến.")
    if len(result)>1:
        st.caption("Bộ lọc dưới đây chỉ áp dụng cho bảng chi tiết và tệp CSV.")
    return


def filter_table(st, result, key):
    left,right=st.columns([1,2])
    query=left.text_input("Tìm theo tên",key=key+"_query",placeholder="Nhập tên công việc…")
    levels=right.multiselect("Lọc theo mức rủi ro", LEVELS, key=key+"_levels",placeholder="Tất cả các mức")
    frame=result[result.task.str.casefold().str.contains(query.strip().casefold(),regex=False)]
    if levels:
        frame=frame[frame.risk_level.isin(levels)]
    st.caption(f"Hiển thị {len(frame)}/{len(result)} dòng.")
    return frame


def render_table(st, table, formats, filename):
    if table.empty:
        st.info("Không tìm thấy công việc phù hợp. Hãy xóa từ khóa hoặc bỏ bộ lọc.")
        return
    style = table.style.format(formats, na_rep="—")
    style = style.apply(lambda s: [f"background-color: {COLOR_BG[v]}; color: #1b2028; font-weight: bold"
                                  for v in s], subset=["Mức rủi ro"])
    st.dataframe(style, width="stretch", hide_index=True)
    st.download_button("Tải bảng kết quả CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv", key=filename)


def render_matrix(st, result):
    st.subheader("Ma trận rủi ro 3 × 3")
    st.caption("Hàng: xác suất · Cột: tác động kỳ vọng. Mỗi ô ghi số công việc và mức rủi ro.")
    counts = risk_matrix(result)
    names = ["Thấp", "Vừa", "Cao"]
    cells = pd.DataFrame([[f"{int(counts.loc[p, i])} · {MATRIX[p, i]}" for i in BANDS]
                          for p in BANDS], columns=names, index=names)
    colors = pd.DataFrame([[f"background-color: {COLOR_BG[MATRIX[p,i]]}; color: #1b2028"
                            for i in BANDS] for p in BANDS], columns=names, index=names)
    st.dataframe(cells.style.apply(lambda _: colors, axis=None), width="stretch")


SW_COLUMNS = ["Tên việc", "Loại issue", "Mức ưu tiên", "Story point",
              "Số việc đang mở", "Hạn dự kiến"]


def load_software():
    files = [ARTIFACTS / "software_model.joblib", ARTIFACTS / "software_model_metadata.json"]
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu artifacts/" + ", artifacts/".join(missing) +
                                ". Hãy chạy NV9 trước.")
    meta = json.loads(files[1].read_text(encoding="utf-8"))
    if meta.get("sklearn_version") != sklearn.__version__:
        raise ValueError("Phiên bản scikit-learn không khớp NV9: cần " +
                         str(meta.get("sklearn_version")) + ", hiện có " + sklearn.__version__)
    if meta.get("features") != list(SOFTWARE_FEATURES):
        raise ValueError("Đặc trưng trong metadata không khớp SoftwareDomain.")
    if (tuple(meta.get("p_thresholds", [])) != SOFTWARE_P_THRESHOLDS or
            tuple(meta.get("impact_thresholds", [])) != SOFTWARE_IMPACT_THRESHOLDS):
        raise ValueError("Ngưỡng rủi ro không khớp NV9.")
    model = joblib.load(files[0])
    if set(model.classes_) != set(SOFTWARE_LABELS):
        raise ValueError("Model NV9 không có đủ hai nhãn.")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != list(SOFTWARE_FEATURES):
        raise ValueError("Thứ tự đặc trưng model không khớp NV9.")
    software_categories(model)
    return model, meta


def software_categories(model):
    encoder = model.named_steps["prep"].named_transformers_["cat"].named_steps["encode"]
    opts = [[str(v) for v in group if not blank(v) and str(v) != "UNKNOWN"]
            for group in encoder.categories_[:2]]
    if len(opts) != 2 or any(not v for v in opts):
        raise ValueError("Không đọc được loại issue và mức ưu tiên từ model NV9.")
    return opts[0], opts[1]


def example_software(model):
    types, priorities = software_categories(model)
    pick = lambda options, value, i: value if value in options else options[i % len(options)]
    today = date.today()
    return pd.DataFrame([
        ["Sửa lỗi đăng nhập", pick(types, "Bug", 0), pick(priorities, "Major", 0), 5., 12, str(today + timedelta(days=7))],
        ["Tạo chức năng tìm kiếm", pick(types, "Story", 1), pick(priorities, "Critical", 1), 8., 18, str(today + timedelta(days=14))],
        ["Cập nhật tài liệu", pick(types, "Task", 2), pick(priorities, "Minor", 2), 2., 5, ""],
        ["Kiểm thử API", pick(types, "Task", 2), pick(priorities, "Major", 0), 3., 9, str(today + timedelta(days=10))],
    ], columns=SW_COLUMNS)


def validate_software_input(raw, model):
    types, priorities = software_categories(model)
    if not set(SW_COLUMNS).issubset(raw.columns):
        raise ValueError("Bảng thiếu cột. Hãy tải lại trang.")
    if len(raw) > MAX_ROWS:
        raise ValueError(f"Chỉ hỗ trợ tối đa {MAX_ROWS} công việc một lần.")
    records, errors = [], []
    for i, (_, row) in enumerate(raw[SW_COLUMNS].iterrows(), 1):
        if all(blank(v) for v in row):
            continue
        try:
            if blank(row["Tên việc"]):
                raise ValueError("thiếu tên việc")
            if row["Loại issue"] not in types or row["Mức ưu tiên"] not in priorities:
                raise ValueError("hãy chọn loại issue và ưu tiên trong danh sách")
            if blank(row["Story point"]):
                raise ValueError("thiếu story point")
            sp = float(row["Story point"])
            if not np.isfinite(sp) or not 0.000001 <= sp <= 100:
                raise ValueError("story point phải lớn hơn hoặc bằng 0.000001 và không vượt 100")
            if blank(row["Số việc đang mở"]):
                raise ValueError("thiếu số việc đang mở")
            workload = float(row["Số việc đang mở"])
            if not np.isfinite(workload) or not 0 <= workload <= 1000000 or not workload.is_integer():
                raise ValueError("số việc đang mở phải là số nguyên không âm, tối đa 1.000.000")
            due = None if blank(row["Hạn dự kiến"]) else parse_date(row["Hạn dự kiến"])
            records.append({"task": str(row["Tên việc"]).strip(), "issue_type": row["Loại issue"],
                            "priority": row["Mức ưu tiên"], "story_point": sp,
                            "workload_open": int(workload), "due": due})
        except (ValueError, TypeError) as exc:
            errors.append(f"Dòng {i}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    if not records:
        raise ValueError("Hãy nhập ít nhất một công việc.")
    return pd.DataFrame(records)


def analyze_software(raw, model):
    clean = validate_software_input(raw, model)
    return SoftwareDomain().predict_risk(model, clean)


def software_scenario(before, model, action, amount):
    """Same work items, change one feature; never interpret as causal."""
    clean = before[["task", "issue_type", "priority", "story_point", "workload_open", "due"]].copy()
    if action == "workload_open":
        if not 0 <= amount <= 100:
            raise ValueError("Tỷ lệ giảm không hợp lệ.")
        clean["workload_open"] = np.floor(clean.workload_open * (1 - amount / 100)).astype(int)
    elif action == "story_point":
        if not 0 <= amount < 100:
            raise ValueError("Tỷ lệ giảm không hợp lệ.")
        clean["story_point"] = (clean.story_point * (1 - amount / 100)).clip(lower=.000001)
    elif action == "priority":
        if amount not in software_categories(model)[1]:
            raise ValueError("Mức ưu tiên không hợp lệ.")
        clean["priority"] = amount
    else:
        raise ValueError("Kịch bản chưa được hỗ trợ.")
    after = SoftwareDomain().predict_risk(model, clean)
    return after, mitigation(before, after)


def software_display(result):
    table = result[["task", "issue_type", "priority", "story_point", "workload_open", "due",
                    "p_normal", "p_risk", "risk_score", "risk_level"]].copy()
    table.columns = ["Tên việc", "Loại issue", "Ưu tiên", "Story point", "Số việc mở",
                     "Hạn dự kiến", "Bình thường", "Trễ tương đối", "Điểm rủi ro", "Mức rủi ro"]
    return table


def show_software_results(st, result, model):
    render_kpis(st, result, "Công việc", "Điểm rủi ro TB", "SP")
    st.caption("Điểm rủi ro = P(trễ tương đối) × story point. Không phải chi phí, số giờ hay xác suất trễ hạn dự kiến.")
    formats = {"Story point": "{:.2f}", "Bình thường": "{:.1%}",
               "Trễ tương đối": "{:.1%}", "Điểm rủi ro": "{:.2f}"}
    overview(st,result,"software")
    selected=filter_table(st,result,"software")
    st.subheader("Rủi ro từng công việc")
    render_table(st, software_display(selected), formats, "software_risk.csv")
    render_matrix(st, result)
    st.subheader(f"{min(5,len(result))} công việc cần ưu tiên")
    top = result.assign(level_order=result.risk_level.map({k:i for i,k in enumerate(LEVELS)}))
    top = top.sort_values(["level_order", "risk_score"], ascending=False).head(5)
    st.dataframe(software_display(top).style.format(formats, na_rep="—"), hide_index=True, width="stretch")

    st.subheader("Thử phương án giảm rủi ro (what-if)")
    choices = {v["factor"]: v["action"] for v in SoftwareDomain().mitigation_options()}
    action = st.selectbox("Phương án", list(choices), format_func=lambda k: choices[k],
                          key="sw_whatif_action")
    if action == "priority":
        amount = st.selectbox("Mức ưu tiên mới cho các việc", software_categories(model)[1],
                              key="sw_whatif_priority")
    else:
        amount = st.slider("Tỷ lệ giảm (%)", 0, 90, 30, 5, key=f"sw_whatif_{action}")
    after, comparison = software_scenario(result, model, action, amount)
    c1, c2, c3 = st.columns(3)
    c1.metric("P(trễ) trước", f"{comparison['before_p']:.1%}")
    c2.metric("P(trễ) sau", f"{comparison['after_p']:.1%}",
              f"{-comparison['delta_p']*100:+.2f} điểm %",
              delta_color="inverse")
    c3.metric("Điểm rủi ro TB sau", f"{comparison['after_loss']:.2f} SP",
              f"{-comparison['delta_loss']:+.2f} SP", delta_color="inverse")
    side = pd.DataFrame({"Tên việc": result.task,
                         "P(trễ) trước": result.p_risk, "P(trễ) sau": after.p_risk,
                         "Điểm trước": result.risk_score, "Điểm sau": after.risk_score})
    side["Đầu vào trước"]=result[action]
    side["Đầu vào sau"]=after[action]
    st.caption(f"Thay đổi xác suất trung bình (sau − trước) {100*(comparison['after_p']-comparison['before_p']):+.5f} điểm phần trăm.")
    st.dataframe(side.style.format({"P(trễ) trước": "{:.4%}", "P(trễ) sau": "{:.4%}",
                                    "Điểm trước": "{:.2f}", "Điểm sau": "{:.2f}"}),
                 hide_index=True, width="stretch")
    st.caption("Chỉ mô phỏng thay đổi đặc trưng trên cùng các công việc, không phải bằng chứng nhân quả. "
               "Giảm story point chỉ thay đổi ước lượng từng việc, không mô phỏng đầy đủ các việc con mới. "
               "Nếu xác suất tăng, giữ nguyên kết quả và xem đó là giới hạn của mô hình.")


def show_software_exploration(st):
    st.subheader("Dữ liệu TAWOS")
    st.caption("Biểu đồ và kết quả thực nghiệm trên bộ dữ liệu NV9; không phải dữ liệu vừa nhập.")
    pics = [("tawos_eda_type.png", "Rủi ro theo loại issue"),
            ("tawos_eda_story_point.png", "Rủi ro theo story point"),
            ("tawos_eda_workload.png", "Rủi ro theo số công việc mở"),
            ("tawos_risk_validation.png", "Kiểm chứng mức rủi ro")]
    cols = st.columns(2)
    for i, (filename, title) in enumerate(pics):
        with cols[i % 2]:
            st.markdown(f"**{title}**")
            path = FIGURES / filename
            if path.is_file():
                st.image(str(path), width="stretch")
            else:
                st.caption(f"Chưa có figures/{filename}.")
    path = REPORT / "tawos_model_comparison.csv"
    if path.is_file():
        st.subheader("So sánh mô hình NV9")
        try:
            st.dataframe(pd.read_csv(path), hide_index=True, width="stretch")
        except (ValueError, OSError):
            st.caption("Chưa đọc được bảng so sánh NV9.")


def show_software_limits(st):
    st.subheader("Giả định và giới hạn")
    st.markdown("""
- TAWOS là dữ liệu dự án phần mềm mã nguồn mở, không đại diện cho tất cả doanh nghiệp.
- Nhãn trễ tương đối: thời gian giải quyết vượt phân vị 75% từ tập huấn luyện theo dự án và loại issue (có nhóm dự phòng). Không phải trễ deadline thực tế.
- Đầu vào là thông tin được biết tại mốc dự báo của NV9, ngay trước trạng thái In Progress đầu tiên; ngày hạn nhập chỉ để lập kế hoạch, không là biến mô hình.
- Không yêu cầu mã người báo việc, độ dài mô tả, tháng hoặc thứ tạo issue; các biến này được xử lý thiếu bằng pipeline đã huấn luyện. Dự báo với thông tin rút gọn có thể kém hơn đánh giá NV9.
- Số việc đang mở cần cùng cách tính với workload_open của NV9. Story point chỉ là proxy độ phức tạp tương đối, không quy đổi thành giờ hay tiền.
- Chưa mô hình hóa chi phí nhân sự, phạt hợp đồng, năng lực nhóm, quan hệ phụ thuộc, lịch làm việc và hạn giao thực tế. Cần thêm các dữ liệu này để triển khai và kiểm chứng trong doanh nghiệp.
- Dùng dự báo để tham khảo; không thay thế quyết định của quản lý dự án. Không nhập dữ liệu mật, tên người hoặc thông tin định danh.
""")


def software_page(st):
    st.caption("Hỗ trợ lập kế hoạch dự án phần mềm theo mô hình TAWOS.")
    @st.cache_resource(show_spinner="Đang nạp mô hình NV9...")
    def cached_software(stamps):
        return load_software()
    try:
        paths = [ARTIFACTS / "software_model.joblib", ARTIFACTS / "software_model_metadata.json"]
        stamps = tuple(p.stat().st_mtime_ns if p.is_file() else None for p in paths)
        model, meta = cached_software(stamps)
        types, priorities = software_categories(model)
    except Exception as exc:
        st.error(f"Không thể nạp mô hình NV9: {exc}")
        st.info("Chế độ sinh viên vẫn dùng được. Kiểm tra artifacts NV9 và venv.")
        return
    tabs = st.tabs(["Nhập thông tin", "Kết quả", "Khám phá dữ liệu TAWOS", "Giả định và giới hạn"])
    with tabs[0]:
        st.subheader("Danh sách công việc")
        st.write("Nhập story point và số việc đang mở. Hạn dự kiến không bắt buộc (YYYY-MM-DD).")
        st.caption("Loại issue và ưu tiên theo danh mục của mô hình TAWOS; không nhập dữ liệu cá nhân.")
        if "sw_example" not in st.session_state:
            st.session_state["sw_example"] = example_software(model)
        raw = st.data_editor(st.session_state["sw_example"], num_rows="dynamic", hide_index=True,
                             width="stretch", key="sw_editor", column_config={
            "Tên việc": st.column_config.TextColumn("Tên việc", required=True),
            "Loại issue": st.column_config.SelectboxColumn("Loại issue", options=types),
            "Mức ưu tiên": st.column_config.SelectboxColumn("Mức ưu tiên", options=priorities),
            "Story point": st.column_config.NumberColumn("Story point", min_value=.000001, max_value=100., format="%.2f"),
            "Số việc đang mở": st.column_config.NumberColumn("Số việc đang mở", min_value=0, max_value=1000000, step=1),
            "Hạn dự kiến": st.column_config.TextColumn("Hạn dự kiến (YYYY-MM-DD)"),
        })
        st.session_state["sw_draft"]=raw.copy()
        sig = fingerprint(raw, {"model_stamps": stamps})
        if st.button("Phân tích rủi ro", type="primary", key="sw_analyze"):
            st.session_state.pop("sw_result", None)
            st.session_state.pop("sw_signature", None)
            try:
                st.session_state["sw_result"] = analyze_software(raw, model)
                st.session_state["sw_signature"] = sig
                st.success("Đã phân tích. Mở tab Kết quả để xem ma trận và thử phương án.")
            except (ValueError, TypeError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Không thể phân tích: {type(exc).__name__}. Kiểm tra mô hình NV9.")
    with tabs[1]:
        saved = st.session_state.get("sw_result")
        if saved is None:
            st.info("Hãy nhập công việc và nhấn Phân tích rủi ro.")
        elif sig != st.session_state.get("sw_signature"):
            st.warning("Thông tin đã đổi. Hãy phân tích lại.")
        else:
            show_software_results(st, saved, model)
    with tabs[2]:
        show_software_exploration(st)
    with tabs[3]:
        show_software_limits(st)


def main():
    import streamlit as st
    st.set_page_config(page_title="Lịch & rủi ro", page_icon="📅", layout="wide")
    st.markdown("""<style>
    .block-container{max-width:1300px;padding-top:3.7rem;padding-bottom:4rem}
    .summary-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:10px 0}
    .summary-grid>div{padding:16px;border-radius:12px;background:#142738;color:white}
    .summary-grid span{font-size:.94rem;color:#d8e2ea}
    .summary-grid strong{display:block;font-size:1.8rem;letter-spacing:-.04em}
    .month-grid{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:4px;text-align:center}
    .month-grid>div{border:1px solid #8795aa55;border-radius:8px;min-height:86px;padding:6px;text-align:left}
    .month-grid .off{opacity:.25;background:#8997a822}
    .month-grid span{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#182637;
    padding:2px 5px;border-radius:5px;font-size:.8rem;margin-top:3px}
    .month-grid>b{font-size:.82rem;padding:.5rem 0}
    .st-key-risk_domain label p{font-size:1.02rem}
    [data-testid="stTabs"] button p{font-weight:600;font-size:.96rem}
    [data-testid="stSidebar"] h2{letter-spacing:-.035em}
    @media(max-width:760px){.summary-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
    .summary-grid strong{font-size:1.4rem}.month-grid>div{padding:2px;min-height:65px}
    .month-grid span{font-size:.7rem;padding:1px}}
    </style>""",unsafe_allow_html=True)
    with st.sidebar:
        st.header("Lịch & rủi ro")
        domain=st.radio("Chế độ phân tích", ["Sinh viên","Dự án phần mềm"], key="risk_domain")
        student=domain=="Sinh viên"
        st.divider()
        st.markdown("**Đọc kết quả**")
        st.write("Rủi ro gồm nộp trễ và không nộp." if student else
                 "Trễ tương đối được xác định theo thời gian xử lý trong dữ liệu TAWOS.")
        for level in LEVELS:
            st.markdown(f'<div style="font-size:.84rem"><span style="color:{COLORS[level]}">●</span> &nbsp;{level.capitalize()}</div>',unsafe_allow_html=True)
        st.caption("Mức rủi ro kết hợp xác suất và tác động. Tải CSV để lưu kết quả trước khi đóng trang.")
    if st.session_state.get("last_domain")!=domain:
        st.session_state["last_domain"]=domain
        for table,draft in [("example_table","student_draft"),("sw_example","sw_draft")]:
            if draft in st.session_state:
                st.session_state[table]=st.session_state[draft].copy()
    st.title("Lịch nộp bài" if student else "Rủi ro dự án phần mềm")
    if student:
        student_page(st)
    else:
        software_page(st)


def validate_software_cases(model):
    normal = example_software(model)
    missing = normal.copy()
    missing.loc[0, "Story point"] = np.nan
    same = normal.copy()
    same["Mức ưu tiên"] = same["Mức ưu tiên"].iloc[0]
    cases = [("Bình thường", normal, True), ("Thiếu story point", missing, False),
             ("Cùng mức ưu tiên", same, True), ("Một công việc", normal.iloc[[0]].copy(), True)]
    rows = []
    for name, raw, valid in cases:
        passed, detail = False, ""
        try:
            if valid:
                res = analyze_software(raw, model)
                assert len(res) == len(raw)
                assert np.allclose(res.p_normal + res.p_risk, 1.)
                assert res.p_risk.between(0, 1).all()
                assert res.risk_level.isin(LEVELS).all()
                assert np.allclose(res.risk_score, res.p_risk * res.story_point)
                assert risk_matrix(res).to_numpy().sum() == len(res)
                detail, passed = f"{len(res)} dự báo hợp lệ", True
            else:
                try:
                    validate_software_input(raw, model)
                except ValueError as exc:
                    detail, passed = str(exc), True
                else:
                    detail = "Dữ liệu sai không bị chặn"
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
        rows.append({"case": name, "expected": "Phân tích" if valid else "Báo lỗi",
                     "result": "PASS" if passed else "FAIL", "detail": detail})
    for action, amount in [("workload_open", 30), ("story_point", 30),
                           ("priority", software_categories(model)[1][0])]:
        try:
            before = analyze_software(normal, model)
            after, comp = software_scenario(before, model, action, amount)
            assert len(before) == len(after)
            assert np.isfinite(list(comp.values())).all()
            assert after.p_risk.between(0, 1).all()
            passed, detail = True, "So sánh trước/sau hợp lệ"
        except Exception as exc:
            passed, detail = False, str(exc)
        rows.append({"case": "What-if: " + action, "expected": "So sánh",
                     "result": "PASS" if passed else "FAIL", "detail": detail})
    return pd.DataFrame(rows)


def self_test_all():
    self_test()
    model, _ = load_software()
    results = validate_software_cases(model)
    REPORT.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORT / "software_app_validation.csv", index=False, encoding="utf-8-sig")
    for i, r in enumerate(results.itertuples(index=False), 1):
        print(f"TAWOS test {i}: {r.result}")
    if not results.result.eq("PASS").all():
        raise SystemExit("Co ca FAIL. Xem report/software_app_validation.csv.")
    print("7/7 PASS - Da hoan thanh kiem thu logic NV10!")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test_all()
    else:
        main()
