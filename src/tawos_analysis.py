"""NV9.3-9.7: đặc trưng tại thời điểm trước khi xử lý, EDA, mô hình, rủi ro TAWOS.
Chạy từ thư mục gốc: python src/tawos_analysis.py
Đầu vào: scripts/tawos_extract.py đã tạo issues.csv, projects.csv, changes.csv.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import sklearn
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kruskal
from sklearn.metrics import f1_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

if __package__:
    from .domain_software import (SoftwareDomain, FEATURES, LABELS, LABEL_LATE, LABEL_NORMAL,
        SEED, SOFTWARE_P_THRESHOLDS, SOFTWARE_IMPACT_THRESHOLDS,
        prepare_software_features, software_pipeline, score_software)
    from .risk_core import risk_matrix, summarize, BANDS, LEVELS, MATRIX
else:
    from domain_software import (SoftwareDomain, FEATURES, LABELS, LABEL_LATE, LABEL_NORMAL,
        SEED, SOFTWARE_P_THRESHOLDS, SOFTWARE_IMPACT_THRESHOLDS,
        prepare_software_features, software_pipeline, score_software)
    from risk_core import risk_matrix, summarize, BANDS, LEVELS, MATRIX

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "tawos"
REPORT = ROOT / "report"
FIGURES = ROOT / "figures"
ARTIFACTS = ROOT / "artifacts"
MAX_MINUTES = 365 * 24 * 60
MIN_GROUP = 20
CHUNK_ROWS = 150_000
CLOSED = {"closed", "resolved", "done", "complete", "completed", "finished", "verified",
          "accepted", "released", "cancelled", "canceled", "rejected"}
METHODS = ["dummy", "logistic", "hist"]


def dates(s):
    return pd.to_datetime(s, errors="coerce", format="mixed", utc=True).dt.tz_localize(None)


def numeric(s):
    return pd.to_numeric(s, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def standard_text(s):
    # Numeric fallback in changelog may be Jira IDs, not readable labels.
    v = s.astype("string").str.strip()
    return v.mask(v.eq("") | v.str.fullmatch(r"[0-9]+", na=False)).astype(object).where(v.notna(), np.nan)


def save_csv(df, name):
    df.to_csv(REPORT / name, index=False, encoding="utf-8-sig")


def figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def flag(s):
    return s.astype(str).str.strip().str.lower().isin(["1", "1.0", "true"])


def open_workload(all_issues, cases):
    """Điểm tải tại T: số issue khác mở trước T, chưa có ngày giải quyết cuối trước T.
    Giữ cả issue không có SP, mới mở, chưa đóng. Không dùng độ dài xử lý tương lai.
    Đây là proxy từ dấu thời gian, không dựng lại chính xác các lần reopen.
    """
    result = pd.Series(index=cases.index, dtype=float)
    for proj, group in cases.groupby("Project_ID"):
        events = all_issues.loc[all_issues.Project_ID.eq(proj) & all_issues.Creation_Date.notna()]
        starts = np.sort(events.Creation_Date.to_numpy(dtype="datetime64[ns]").astype("int64"))
        valid_ends = events.Resolution_Date.notna() & events.Resolution_Date.ge(events.Creation_Date)
        ends = np.sort(events.loc[valid_ends, "Resolution_Date"].to_numpy(dtype="datetime64[ns]").astype("int64"))
        times = group.prediction_time.to_numpy(dtype="datetime64[ns]").astype("int64")
        # strictly earlier; own issue is counted only if created before T.
        active = np.searchsorted(starts, times, side="left") - np.searchsorted(ends, times, side="left")
        own = group.Creation_Date.lt(group.prediction_time).astype(int).to_numpy()
        result.loc[group.index] = np.maximum(active-own, 0)
    return result


def load_tables():
    required = [DATA / f for f in ("issues.csv", "projects.csv", "changes.csv")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Thieu file trich xuat: " + ", ".join(missing))
    # Explicit dtypes avoid mixed strings and the loss of issue IDs.
    issues = pd.read_csv(required[0], low_memory=False, dtype={"ID": "int64", "Issue_Key":"string"})
    projs = pd.read_csv(required[1], low_memory=False)
    if issues.ID.duplicated().any() or projs.ID.duplicated().any():
        raise ValueError("ID issue/du an bi trung.")
    for col in ["Creation_Date", "Estimation_Date", "Resolution_Date"]:
        issues[col] = dates(issues[col])
    for col in ["Story_Point", "Resolution_Time_Minutes", "Description_Length", "Project_ID"]:
        issues[col] = numeric(issues[col])
    return issues, projs, required[2]


def build_features_from_extract():
    print("1/6: Doc va loc issue...", flush=True)
    all_issues, projects, changes_path = load_tables()
    audit = []
    def note(stage, n):
        audit.append({"stage": stage, "n": int(n)})
        print(f"  {stage}: {int(n):,}", flush=True)
    note("all_issues", len(all_issues))
    positive_sp = all_issues.Story_Point.gt(0)
    note("positive_story_point_snapshot", positive_sp.sum())
    positive_time = all_issues.Resolution_Time_Minutes.gt(0)
    note("positive_sp_and_time_snapshot", (positive_sp & positive_time).sum())
    closed = (all_issues.Status.astype("string").str.strip().str.lower().isin(CLOSED) &
              all_issues.Resolution.notna() & all_issues.Resolution_Date.notna())
    note("closed_with_resolution", closed.sum())
    mask = (closed & positive_sp & positive_time &
            all_issues.Resolution_Time_Minutes.le(MAX_MINUTES) &
            all_issues.Project_ID.notna() & all_issues.Creation_Date.notna() &
            all_issues.Resolution_Date.ge(all_issues.Creation_Date))
    cases = all_issues.loc[mask].copy()
    note("closed_valid_time_sp_snapshot", len(cases))
    if cases.empty:
        raise ValueError("Khong co issue ung vien. Kiem tra audit va status.")

    # Read only candidate changelog rows (about 56k issue IDs), chunk by chunk.
    print("2/6: Doc lich su thay doi theo tung chunk...", flush=True)
    ids = set(cases.ID)
    chunks = []
    for i, ch in enumerate(pd.read_csv(changes_path, chunksize=CHUNK_ROWS,
            usecols=["ID","Issue_ID","Creation_Date","Kind","Old_Value","New_Value",
                     "Old_Description_Length","New_Description_Length"],
            dtype={"ID":"int64","Issue_ID":"Int64","Kind":"string","Old_Value":"string","New_Value":"string"},
            low_memory=False), start=1):
        ch = ch.loc[ch.Issue_ID.isin(ids)].copy()
        ch["event_time"] = dates(ch["Creation_Date"])
        ch = ch.drop(columns="Creation_Date").dropna(subset=["event_time", "Issue_ID"])
        chunks.append(ch)
        if i % 5 == 0:
            print(f"  Change chunks: {i}", flush=True)
    if not chunks:
        raise ValueError("Khong doc duoc lich su thay doi.")
    changes = pd.concat(chunks, ignore_index=True)
    del chunks
    note("candidate_change_rows", len(changes))
    # Use first observable exact "In Progress" transition; not resolution-derived.
    in_progress = changes.Kind.eq("status") & changes.New_Value.str.strip().str.casefold().eq("in progress").fillna(False)
    starts = changes.loc[in_progress].groupby("Issue_ID").event_time.min()
    cases["prediction_time"] = cases.ID.map(starts)
    cases = cases.loc[cases.prediction_time.notna() &
                      cases.prediction_time.ge(cases.Creation_Date) &
                      cases.prediction_time.lt(cases.Resolution_Date)].copy()
    note("first_in_progress_observed_valid", len(cases))
    if cases.empty:
        raise ValueError("Khong tim thay moc In Progress hop le trong changelog.")

    # Recover values as of immediately before T:
    # earliest observed change >= T has the old value; latest change < T has new value.
    changes = changes.loc[changes.Issue_ID.isin(cases.ID)].copy()
    changes["T"] = changes.Issue_ID.map(cases.set_index("ID").prediction_time)
    changes = changes.sort_values(["event_time","ID"], kind="mergesort")
    future = (changes.loc[changes.event_time.ge(changes["T"])]
              .drop_duplicates(["Issue_ID","Kind"], keep="first"))
    earlier = (changes.loc[changes.event_time.lt(changes["T"])]
               .drop_duplicates(["Issue_ID","Kind"], keep="last"))
    known_changes = changes.groupby("Kind").Issue_ID.agg(lambda s: set(s))
    cases = cases.set_index("ID", drop=False)
    def before_after(kind, old_col="Old_Value", new_col="New_Value"):
        f = future.loc[future.Kind.eq(kind)].set_index("Issue_ID")
        e = earlier.loc[earlier.Kind.eq(kind)].set_index("Issue_ID")
        has_future = cases.index.isin(f.index)
        has_earlier = cases.index.isin(e.index)
        return has_future, has_earlier, f[old_col].reindex(cases.index), e[new_col].reindex(cases.index)

    for kind, snapshot, target in [("type","Type","issue_type"),("priority","Priority","priority")]:
        hf, he, old, previous = before_after(kind)
        reconstructed = cases[snapshot].where(~hf, old)
        reconstructed = reconstructed.where(~(hf & reconstructed.isna() & he), previous)
        cases[target] = standard_text(reconstructed)

    hf, he, old, previous = before_after("story_point")
    sp = cases.Story_Point.where(~hf, numeric(old))
    sp = sp.where(~(hf & sp.isna() & he), numeric(previous))
    # If no future change, latest known earlier value is the as-of value.
    sp = sp.where(~(~hf & he), numeric(previous))
    # Must have evidence of a recorded estimate strictly before work began.
    known_before = cases.Estimation_Date.notna() & cases.Estimation_Date.lt(cases.prediction_time)
    known_before |= he & numeric(previous).gt(0)
    unexplained = flag(cases.Story_Point_Changed_After_Estimation) & ~cases.index.isin(
        known_changes.get("story_point", set()))
    cases["story_point"] = sp.where(known_before & ~unexplained)
    note("story_point_known_before_start_positive_le100",
         cases.story_point.between(0.000001,100).sum())

    hf, he, old, previous = before_after("description", "Old_Description_Length", "New_Description_Length")
    desc = cases.Description_Length.where(~hf, numeric(old))
    desc = desc.where(~(hf & desc.isna() & he), numeric(previous))
    no_desc_history = flag(cases.Description_Changed_After_Estimation) & ~cases.index.isin(
        known_changes.get("description", set()))
    cases["description_length"] = desc.where(~no_desc_history & desc.ge(0))
    hf, he, _, _ = before_after("reporter")
    # Export did not retain reporter names/old IDs: cannot recover an old reporter.
    cases["reporter_id"] = cases.Reporter_ID.where(~hf).map(
        lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer() else np.nan)
    cases = cases.loc[cases.story_point.between(0.000001,100)].copy()
    note("eligible_pre_start_story_point", len(cases))
    if len(cases) < 100:
        save_csv(pd.DataFrame(audit), "tawos_cleaning_audit.csv")
        raise ValueError("Qua it issue du dieu kien (<100). Xem tawos_cleaning_audit.csv.")

    cases["workload_open"] = open_workload(all_issues, cases)
    cases["creation_month"] = cases.Creation_Date.dt.month
    cases["creation_weekday"] = cases.Creation_Date.dt.dayofweek
    cases["project_id"] = cases.Project_ID.astype(int)
    cases["project"] = cases.project_id.map(projects.set_index("ID").Project_Key).fillna(
        cases.project_id.astype(str))
    cases["issue_id"] = cases.ID
    cases["resolution_minutes"] = cases.Resolution_Time_Minutes
    cases["resolution_date"] = cases.Resolution_Date
    # Do not expose original report text, issue URL or reporter identity in public reports.
    keep = ["issue_id","project_id","project","prediction_time","resolution_date","resolution_minutes"] + FEATURES
    out = cases[keep].sort_values(["prediction_time","issue_id"]).reset_index(drop=True)
    note("final_eligible", len(out))
    save_csv(pd.DataFrame(audit), "tawos_cleaning_audit.csv")
    save_csv(pd.DataFrame({"feature":FEATURES,"missing":out[FEATURES].isna().sum().to_numpy(),
                           "missing_rate":out[FEATURES].isna().mean().to_numpy()}),
             "tawos_feature_missingness.csv")
    out.to_csv(DATA / "features.csv", index=False, encoding="utf-8-sig")
    return out, audit


def threshold_fit(train):
    """Train-only Q75 by (project, type), fallback type -> global for small/unseen groups."""
    a = train.copy()
    a["issue_type"] = a.issue_type.fillna("UNKNOWN").astype(str)
    group = (a.groupby(["project_id","issue_type"]).resolution_minutes
             .agg(n="size", q75=lambda s:s.quantile(.75)).reset_index())
    by_type = (a.groupby("issue_type").resolution_minutes
               .agg(n="size", q75=lambda s:s.quantile(.75)).reset_index())
    valid = group.loc[group.n.ge(MIN_GROUP)]
    valid_type = by_type.loc[by_type.n.ge(MIN_GROUP)]
    return {"by_project_type": {f"{int(r.project_id)}|{r.issue_type}":float(r.q75)
                                for r in valid.itertuples(index=False)},
            "by_type": {r.issue_type:float(r.q75) for r in valid_type.itertuples(index=False)},
            "global":float(a.resolution_minutes.quantile(.75)),
            "min_group_n":MIN_GROUP}


def apply_labels(frame, thresholds):
    out = frame.copy()
    ty = out.issue_type.fillna("UNKNOWN").astype(str)
    keys = out.project_id.astype(int).astype(str)+"|"+ty
    specific = keys.map(thresholds["by_project_type"])
    common = ty.map(thresholds["by_type"])
    out["threshold_source"] = np.where(specific.notna(), "project_type",
                                      np.where(common.notna(), "type", "global"))
    out["late_threshold_minutes"] = specific.fillna(common).fillna(thresholds["global"])
    out["status"] = np.where(out.resolution_minutes.gt(out.late_threshold_minutes),
                             LABEL_LATE,LABEL_NORMAL)
    return out


def chronological_split(df, test_size=.2):
    df = df.sort_values("prediction_time")
    if len(df) < 50:
        raise ValueError("Qua it dong cho chia thoi gian.")
    cutoff = df.prediction_time.iloc[min(len(df)-1, int(len(df)*(1-test_size)))]
    # training labels must have been observed before the cut.
    train = df.loc[df.prediction_time.lt(cutoff) & df.resolution_date.lt(cutoff)].copy()
    test = df.loc[df.prediction_time.ge(cutoff)].copy()
    removed = int((df.prediction_time.lt(cutoff) & df.resolution_date.ge(cutoff)).sum())
    if len(train) < 30 or len(test) < 10:
        raise ValueError("Tap train/test theo thoi gian qua nho.")
    return train, test, cutoff, removed


def evaluate(model, test):
    X = prepare_software_features(test)
    y = test.status
    pred = model.predict(X)
    p = model.predict_proba(X)[:,list(model.classes_).index(LABEL_LATE)]
    actual = y.eq(LABEL_LATE).astype(int)
    return {"macro_f1":float(f1_score(y,pred,labels=LABELS,average="macro",zero_division=0)),
            "roc_auc":float(roc_auc_score(actual,p)) if actual.nunique()==2 else np.nan,
            "brier":float(brier_score_loss(actual,p)), "actual_late_rate":float(actual.mean())}


def train_model(name, train):
    if train.status.nunique()!=2:
        raise ValueError("Train can du 2 nhan: " + str(train.status.value_counts().to_dict()))
    model = software_pipeline(name)
    model.fit(prepare_software_features(train), train.status)
    return model


def grouped_descriptives(data, group):
    return (data.assign(late=data.status.eq(LABEL_LATE).astype(int))
            .groupby(group, observed=True, dropna=False)
            .agg(n=("late","size"),late_rate=("late","mean"),
                 median_resolution_minutes=("resolution_minutes","median")).reset_index())


def plot_rates(data, group, filename, title, max_groups=15):
    table = grouped_descriptives(data,group)
    table = table.sort_values("n",ascending=False).head(max_groups)
    fig, ax = plt.subplots(figsize=(10,max(3,min(9,1.8+len(table)*.4))))
    ax.barh(table[group].astype(str),table.late_rate,color="#447c9d")
    ax.invert_yaxis()
    ax.set(title=title,xlim=(0,1),xlabel="Relative late rate")
    figure(fig,filename)


def eda(data):
    data=data.copy()
    data["story_point_band"]=pd.cut(data.story_point,[0,2,5,13,100],include_lowest=True)
    data["workload_band"]=pd.qcut(data.workload_open,4,duplicates="drop")
    if data.workload_band.isna().all():
        data["workload_band"]="all"
    for group,name,title in [
        ("project","project","Relative late rate by project"),
        ("issue_type","type","Relative late rate by issue type"),
        ("story_point_band","story_point","Relative late rate by story-point band"),
        ("workload_band","workload","Relative late rate by workload quartile")]:
        save_csv(grouped_descriptives(data,group),f"tawos_eda_{name}.csv")
        plot_rates(data,group,f"tawos_eda_{name}.png", title)
    per_project = [g.resolution_minutes.to_numpy() for _,g in data.groupby("project") if len(g)>=MIN_GROUP]
    stat = p = np.nan
    if len(per_project)>=2 and np.unique(np.concatenate(per_project)).size>1:
        stat,p = kruskal(*per_project)
    save_csv(pd.DataFrame([{"test":"Kruskal-Wallis on resolution minutes","projects":len(per_project),
                            "statistic":stat,"p_value":p}]),"tawos_kruskal.csv")
    counts = data.project.value_counts().head(10).index
    fig,ax=plt.subplots(figsize=(10,5))
    ax.boxplot([np.log1p(data.loc[data.project.eq(k),"resolution_minutes"]) for k in counts],
               showfliers=False)
    ax.set_xticks(range(1,len(counts)+1),counts)
    ax.tick_params(axis="x",rotation=40)
    ax.set(title="Resolution time across largest training projects",ylabel="log(1 + minutes)")
    figure(fig,"tawos_resolution_time.png")


def risk_reports(out):
    # Keep detailed individual issue rows local; exclude reporter_id from exports.
    keep=["issue_id","project","prediction_time","story_point","workload_open","status",
          "p_risk","p_normal","risk_score","risk_level","threshold_source"]
    out[keep].to_csv(DATA/"risk_table.csv",index=False,encoding="utf-8-sig")
    top=out.sort_values("risk_score",ascending=False).head(10).copy()
    # No Jira link, reporter or author ID in public report. Use dataset's internal issue ID.
    save_csv(top[["issue_id","project","story_point","workload_open","p_risk",
                  "risk_score","risk_level"]],"tawos_top10_risk.csv")
    save_csv(summarize(out,"project").rename(columns={"mean_loss":"mean_risk_score",
             "total_loss":"total_risk_score"}),"tawos_risk_by_project.csv")
    matrix=risk_matrix(out)
    matrix.to_csv(REPORT/"tawos_risk_matrix.csv",encoding="utf-8-sig")
    check=summarize(out,"risk_level").set_index("risk_level").reindex(LEVELS)
    check["n"]=check.n.fillna(0).astype(int)
    check=check.rename(columns={"mean_loss":"mean_risk_score","total_loss":"total_risk_score"})
    check.to_csv(REPORT/"tawos_risk_validation.csv",encoding="utf-8-sig")
    prob=summarize(out,"p_level").set_index("p_level").reindex(BANDS)
    prob.to_csv(REPORT/"tawos_probability_validation.csv",encoding="utf-8-sig")
    valid=check.loc[check.n.gt(0)]
    monotone=len(valid)>=2 and valid.actual_rate.is_monotonic_increasing
    fig,ax=plt.subplots(figsize=(8,5))
    ax.bar(["Low","Medium","High","Critical"],check.actual_rate*100,
           color=["#6a9d76","#d1af46","#e59146","#c54b56"])
    ax.set(title="TAWOS risk validation - temporal test",ylabel="Actual relative late rate (%)",ylim=(0,100))
    figure(fig,"tawos_risk_validation.png")
    from matplotlib.colors import ListedColormap
    severity=np.array([[LEVELS.index(MATRIX[(p,i)]) for i in BANDS] for p in BANDS])
    fig,ax=plt.subplots(figsize=(7,5))
    ax.imshow(severity,cmap=ListedColormap(["#bce4c4","#f2e1a7","#f5b77d","#e28c95"]),vmin=0,vmax=3)
    for i,p in enumerate(BANDS):
        for j,s in enumerate(BANDS):
            ax.text(j,i,f"{matrix.loc[p,s]:,}\n{['Low','Medium','High','Critical'][severity[i,j]]}",
                    ha="center",va="center",color="#202020")
    ax.set(xticks=range(3),xticklabels=["Low","Medium","High"],
           yticks=range(3),yticklabels=["Low","Medium","High"],
           xlabel="Expected effort-point risk",ylabel="P(relative late)",title="TAWOS risk matrix")
    ax.invert_yaxis()
    figure(fig,"tawos_risk_matrix.png")
    return check,monotone


def comparison(train, test):
    # descriptive comparison, not a matched cross-domain causal test
    m=float(train.workload_open.median())
    s=test.copy()
    s["group"]=np.where(s.workload_open.gt(m),"above_train_median","at_or_below_train_median")
    rows=[]
    for key,g in s.groupby("group"):
        rows.append({"domain":"TAWOS","group":key,"n":len(g),
                     "actual_risk_rate":g.status.eq(LABEL_LATE).mean(),
                     "definition":f"Workload open split at train median={m:.1f}; temporal test"})
    path=ROOT/"data"/"processed"/"features.parquet"
    if path.is_file():
        try:
            o=pd.read_parquet(path,columns=["crowding_7d","other_crowding_7d","status"])
            o["group"]=np.where((o.crowding_7d+o.other_crowding_7d).gt(0),"crowding_yes","crowding_no")
            for key,g in o.groupby("group"):
                rows.append({"domain":"OULAD","group":key,"n":len(g),
                             "actual_risk_rate":g.status.ne("ON_TIME").mean(),
                             "definition":"Other deadline +/-7d; historical descriptive rows (not test only)"})
        except (ImportError,ValueError,KeyError,OSError) as exc:
            rows.append({"domain":"OULAD","group":"unavailable","n":0,
                         "actual_risk_rate":np.nan,"definition":type(exc).__name__})
    else:
        rows.append({"domain":"OULAD","group":"unavailable","n":0,
                     "actual_risk_rate":np.nan,"definition":"features.parquet missing"})
    table=pd.DataFrame(rows)
    save_csv(table,"tawos_oulad_comparison.csv")
    return table


def run(df):
    print("3/6: Chia train/validation/test theo thoi gian...",flush=True)
    train_raw,test_raw,cutoff,purged=chronological_split(df)
    inner_raw,val_raw,val_cut,inner_purged=chronological_split(train_raw,test_size=.2)
    inner_thresholds=threshold_fit(inner_raw)
    inner=apply_labels(inner_raw,inner_thresholds)
    val=apply_labels(val_raw,inner_thresholds)
    threshold=threshold_fit(train_raw)
    train=apply_labels(train_raw,threshold)
    test=apply_labels(test_raw,threshold)
    save_csv(pd.DataFrame([{"split":"inner_train","n":len(inner),"cutoff":val_cut,"purged":inner_purged},
                           {"split":"validation","n":len(val),"cutoff":val_cut,"purged":0},
                           {"split":"final_train","n":len(train),"cutoff":cutoff,"purged":purged},
                           {"split":"temporal_test","n":len(test),"cutoff":cutoff,"purged":0}]),
             "tawos_splits.csv")
    print(f"Train={len(train):,}, test={len(test):,}, purged={purged:,}",flush=True)
    print("4/6: EDA, baseline, Logistic Regression, HistGradientBoosting...",flush=True)
    eda(train)
    scores={}
    for name in METHODS:
        print("  Validation:",name,flush=True)
        model=train_model(name,inner)
        scores[name]=evaluate(model,val)
        del model
    best=max(("logistic","hist"),key=lambda n:scores[n]["macro_f1"])
    result=[]
    selected=None
    for name in METHODS:
        print("  Temporal test:",name,flush=True)
        model=train_model(name,train)
        result.append({"model":name,"validation_macro_f1":scores[name]["macro_f1"],
                       "selected":name==best,**evaluate(model,test)})
        if name==best:
            selected=model
        else:
            del model
    table=pd.DataFrame(result)
    save_csv(table,"tawos_model_comparison.csv")
    print(table.to_string(index=False),flush=True)

    print("5/6: Ma tran rui ro va kiem chung...",flush=True)
    out=score_software(selected,test)
    check,monotone=risk_reports(out)
    print(check[["n","mean_probability","actual_rate"]].to_string(),flush=True)
    print("Actual risk increases by level:",monotone,flush=True)
    test.threshold_source.value_counts().rename_axis("source").reset_index(name="n").to_csv(
        REPORT/"tawos_label_threshold_sources.csv",index=False,encoding="utf-8-sig")
    joblib.dump(selected,ARTIFACTS/"software_model.joblib",compress=3)
    metadata={"source":"TAWOS 1.1","selected_model":best,"sklearn_version":sklearn.__version__,
              "features":FEATURES,"classes":list(selected.classes_),
              "prediction_time":"Immediately before first logged In Progress",
              "label_definition":"Resolution_Time_Minutes > training Q75 (project/type, fallback type/global)",
              "thresholds":threshold,"cutoff":str(cutoff),"train_rows":len(train),"test_rows":len(test),
              "risk_formula":"p_late * story_point, effort-point units, not money",
              "p_thresholds":list(SOFTWARE_P_THRESHOLDS),"impact_thresholds":list(SOFTWARE_IMPACT_THRESHOLDS)}
    (ARTIFACTS/"software_model_metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")

    print("6/6: Kiem tra tren du an chua thay va so sanh OULAD...",flush=True)
    # Fixed architecture HGB, independent of temporal model selection.
    if df.project_id.nunique()>=2:
        tr_idx,te_idx=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(df,groups=df.project_id))
        tr0,te0=df.iloc[tr_idx].copy(),df.iloc[te_idx].copy()
        assert not set(tr0.project_id)&set(te0.project_id)
        q=threshold_fit(tr0)
        tr,te=apply_labels(tr0,q),apply_labels(te0,q)
        hgb=train_model("hist",tr)
        shift=pd.DataFrame([{"experiment":"Temporal (HGB)", "train_n":len(train),"test_n":len(test),
                              "project_overlap":"possible","macro_f1":float(table.loc[table.model.eq("hist"),"macro_f1"].iloc[0]),
                              "roc_auc":float(table.loc[table.model.eq("hist"),"roc_auc"].iloc[0])},
                            {"experiment":"Unseen projects (HGB)","train_n":len(tr),"test_n":len(te),
                             "project_overlap":0,"heldout_projects":", ".join(sorted(te.project.unique().astype(str))),
                             **evaluate(hgb,te)}])
    else:
        shift=pd.DataFrame([{"experiment":"Unseen projects","note":"Fewer than two eligible projects"}])
    save_csv(shift,"tawos_distribution_shift.csv")
    comp=comparison(train,test)
    print(shift.to_string(index=False),flush=True)
    # Notes preserve both favorable and unfavorable outcomes.
    notes=[
        "# NV9 – TAWOS: rủi ro trễ xử lý issue",
        "",
        "Nguồn: Tawosi, Al-Subaihin, Moussa & Sarro (MSR 2022), https://doi.org/10.1145/3524842.3528029.",
        "TAWOS v1.1: https://doi.org/10.5522/04/21308124; chỉ dùng nghiên cứu, không truy tìm danh tính.",
        "Dữ liệu dự án mã nguồn mở, không đại diện doanh nghiệp; không có deadline chính thức hoặc chi phí nhân sự.",
        "",
        f"- Mẫu: {len(df):,} issue đóng hợp lệ, story point trước bắt đầu >0 và ≤100, thời gian xử lý >0 và ≤365 ngày. Ngưỡng lọc được chọn trước để hạn chế ngoại lệ.",
        "- Mốc dự báo: ngay trước lần chuyển sang trạng thái In Progress đầu tiên được ghi nhận; bỏ issue không có mốc. Có thể bỏ các workflow dùng tên trạng thái khác.",
        "- Khôi phục từ giá trị cũ ở changelog sau mốc hoặc giá trị đã ghi trước mốc; loại SP không có bằng chứng ghi trước mốc; giá trị không khôi phục được giữ thiếu. Reporter ID đã ẩn danh, bỏ ID khi reporter bị đổi về sau và không thể khôi phục. Lịch sử không đầy đủ và việc chọn mẫu hồi cứu có thể gây sai lệch.",
        "- workload_open: số issue khác có ngày tạo trước T và ngày xử lý cuối chưa trước T; xấp xỉ tải công việc, không phục dựng các lần reopen/đóng trung gian. Tháng/thứ lấy từ ngày tạo.",
        "- Nhãn LATE_RESOLUTION = thời gian xử lý > Q75 nhóm dự án/loại; nhóm <20 dòng hoặc không có nhóm train dùng Q75 loại rồi toàn train. Không đặt nhãn bằng phân vị test.",
        f"- Chia thời gian tại {cutoff}; bỏ {purged:,} issue train chưa có kết quả ở thời điểm chia. Chọn mô hình theo validation trước test: {best}.",
        "- Dùng preprocessing fit trên train: impute, scale, one-hot giới hạn số category; mô hình Dummy, Logistic, HGB.",
        "- Kiểm tra dự án mới bằng HGB cố định, nhóm dự án không trùng. Với dự án mới, nhãn dùng ngưỡng type/global đã học từ dự án nguồn, nên không hoàn toàn cùng chuẩn nhóm như dự án cũ; cần đọc chênh lệch có điều kiện.",
        "- Xác suất chưa hiệu chỉnh; điểm rủi ro = P(trễ tương đối) × story point (đơn vị điểm nỗ lực giả định, không phải tiền hay số điểm thực tế bị mất). Mốc xác suất 0.2/0.5 và điểm 1/3 dùng minh họa, không tuning theo test.",
        f"- Tỷ lệ trễ theo mức rủi ro tổng hợp tăng dần: {monotone}. Không điều chỉnh ngưỡng theo test nếu không đơn điệu; đọc thêm nhóm xác suất.",
        "- Kruskal–Wallis chỉ là kiểm định mô tả; các issue trong dự án có thể phụ thuộc, không kết luận nhân quả.",
        "- So sánh OULAD (trễ/không nộp, cửa sổ ±7 ngày) với TAWOS (trễ tương đối, tải issue đang mở) chỉ mang tính khái niệm; mẫu và nhãn khác nhau.",
        "",
        "## Kết quả kiểm chứng",
        "",
        table.to_csv(index=False),
        "",
        shift.to_csv(index=False),
        "",
        comp.to_csv(index=False),
        "",
        "## Giới hạn sử dụng giao diện",
        "Các biến người dùng không biết (reporter, độ dài mô tả, ngày tạo) sẽ được impute; cần cảnh báo ngoài miền. Không dùng để đánh giá cá nhân. Giảm workload, chia nhỏ việc và đổi ưu tiên chỉ nên được mô phỏng như độ nhạy mô hình, không phải kết luận nhân quả.",
    ]
    (REPORT/"tawos_notes.md").write_text("\n".join(notes)+"\n",encoding="utf-8")
    print("\nDa hoan thanh phan tich TAWOS (NV9)!",flush=True)
    return table,shift,monotone


def main():
    for p in (DATA,REPORT,FIGURES,ARTIFACTS):
        p.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        df,_=build_features_from_extract()
        run(df)


if __name__=="__main__":
    main()
