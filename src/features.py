import pandas as pd
import numpy as np
from pathlib import Path


KEYS = [
    "code_module",
    "code_presentation",
    "id_student"
]

LEAKY = [
    "date_submitted",
    "score",
    "lateness_days",
    "final_result",
    "date_unregistration",
    "is_banked",
    "status",
    "prior_mean_score_proxy"
]

FEATURE_COLUMNS = [
    "assessment_type",
    "weight",
    "deadline_day",
    "order_in_module",
    "gap_prev_days",
    "module_length",
    "crowding_7d",
    "crowding_14d",
    "weight_due_7d",
    "other_crowding_7d",
    "other_crowding_14d",
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "num_of_prev_attempts",
    "studied_credits",
    "disability",
    "date_registration",
    "clicks_14d",
    "active_days_14d",
    "clicks_total",
    "prior_late",
    "prior_mean_lateness",
    "has_history"
]


def deadline_crowding(days, weights):
    """Tinh deadline chong nhau."""

    days = np.asarray(days)
    weights = np.asarray(weights)

    distance = np.abs(
        days[:, None] - days[None, :]
    )

    mask7 = distance <= 7
    mask14 = distance <= 14

    np.fill_diagonal(mask7, False)
    np.fill_diagonal(mask14, False)

    return pd.DataFrame({
        "crowding_7d": mask7.sum(axis=1),
        "crowding_14d": mask14.sum(axis=1),
        "weight_due_7d": mask7 @ weights
    })


def make_schedule(assessments):
    """Tao cac dac trung lich nop bai."""

    schedule = assessments[
        assessments["assessment_type"].isin(
            ["TMA", "CMA"]
        )
        & assessments["date"].notna()
    ].copy()

    parts = []

    for _, group in schedule.groupby(
        ["code_module", "code_presentation"]
    ):
        group = group.sort_values(
            ["date", "id_assessment"]
        ).copy()

        group["order_in_module"] = (
            np.arange(len(group)) + 1
        )

        group["gap_prev_days"] = (
            group["date"].diff()
        )

        result = deadline_crowding(
            group["date"],
            group["weight"]
        )

        for col in result.columns:
            group[col] = result[col].to_numpy()

        parts.append(group)

    return pd.concat(parts, ignore_index=True)


def add_other_crowding(df, registrations, schedule):
    """Tinh deadline cua cac mon hoc khac."""

    other = registrations.rename(columns={
        "code_module": "other_module",
        "date_registration": "other_registration",
        "date_unregistration": "other_unregistration"
    })

    cols = [
        "row_id",
        "id_student",
        "code_module",
        "code_presentation",
        "date",
        "T"
    ]

    pairs = df[cols].merge(
        other,
        on=["id_student", "code_presentation"],
        how="inner"
    )

    pairs = pairs[
        (pairs["code_module"] != pairs["other_module"])
        & (pairs["other_registration"] < pairs["T"])
        & (
            pairs["other_unregistration"].isna()
            | (pairs["other_unregistration"] >= pairs["T"])
        )
    ]

    other_schedule = schedule[
        ["code_module", "code_presentation", "date"]
    ].rename(columns={
        "code_module": "other_module",
        "date": "other_date"
    })

    pairs = pairs.merge(
        other_schedule,
        on=["other_module", "code_presentation"],
        how="inner"
    )

    distance = (
        pairs["date"] - pairs["other_date"]
    ).abs()

    for horizon in [7, 14]:
        counts = pairs[
            distance <= horizon
        ].groupby("row_id").size()

        df[f"other_crowding_{horizon}d"] = (
            df["row_id"].map(counts)
            .fillna(0)
            .astype(int)
        )

    return df


def add_activity(df, vle):
    """Tinh hoat dong hoc tap truoc T."""

    # Cong cac ban ghi hoat dong theo ngay; khong tu y xoa dong trung.
    daily = vle.groupby(
        KEYS + ["date"],
        observed=True,
        sort=False,
        as_index=False
    )["sum_click"].sum()

    clicks14 = np.zeros(len(df), dtype=np.int64)
    active14 = np.zeros(len(df), dtype=np.int64)
    total = np.zeros(len(df), dtype=np.int64)

    groups = df.groupby(
        KEYS,
        observed=True,
        sort=False
    ).indices

    times = df["T"].to_numpy()

    for key, group in daily.groupby(
        KEYS,
        observed=True,
        sort=False
    ):
        positions = groups.get(key)

        if positions is None:
            continue

        group = group.sort_values("date")

        days = group["date"].to_numpy()
        clicks = group["sum_click"].to_numpy()

        prefix = np.r_[
            0, np.cumsum(clicks, dtype=np.int64)
        ]

        active = np.r_[
            0, np.cumsum(clicks > 0)
        ]

        t = times[positions]

        end = np.searchsorted(days, t)
        start = np.searchsorted(days, t - 14)
        day0 = np.searchsorted(days, 0)

        clicks14[positions] = (
            prefix[end] - prefix[start]
        )

        active14[positions] = (
            active[end] - active[start]
        )

        total[positions] = (
            prefix[end]
            - prefix[np.minimum(end, day0)]
        )

    df["clicks_14d"] = clicks14
    df["active_days_14d"] = active14
    df["clicks_total"] = total

    return df


def add_history(df, student_assessment):
    """Tinh lich su nop bai truoc T."""

    history = student_assessment[
        [
            "id_student",
            "code_presentation",
            "date",
            "date_submitted",
            "lateness_days",
            "score"
        ]
    ].rename(columns={
        "date": "old_deadline",
        "date_submitted": "old_submitted",
        "lateness_days": "old_lateness",
        "score": "old_score"
    })

    pairs = df[
        [
            "row_id",
            "id_student",
            "code_presentation",
            "T"
        ]
    ].merge(
        history,
        on=["id_student", "code_presentation"],
        how="inner"
    )

    pairs = pairs[
        (pairs["old_deadline"] < pairs["T"])
        & (pairs["old_submitted"] < pairs["T"])
    ].copy()

    pairs["was_late"] = (
        pairs["old_lateness"] > 0
    ).astype(int)

    summary = pairs.groupby("row_id").agg(
        prior_late=("was_late", "sum"),
        prior_mean_lateness=("old_lateness", "mean"),
        prior_mean_score_proxy=("old_score", "mean")
    )

    for col in summary.columns:
        df[col] = df["row_id"].map(summary[col])

    df["has_history"] = (
        df["prior_late"].notna().astype(int)
    )

    return df


def build_feature_table(student_assessment, tables, horizon=7):
    """Tong hop cac dac trung hoc may."""

    df = student_assessment.copy()

    df["deadline_day"] = df["date"]
    df["T"] = df["date"] - horizon

    valid = (
        df["date_registration"].notna()
        & (df["date_registration"] < df["T"])
    )

    print("So cap loai do chua biet dang ky:",
          (~valid).sum())

    df = df[valid].reset_index(drop=True)

    df["row_id"] = np.arange(len(df))

    schedule = make_schedule(tables["assessments"])

    df = df.merge(
        schedule[
            [
                "id_assessment",
                "order_in_module",
                "gap_prev_days",
                "crowding_7d",
                "crowding_14d",
                "weight_due_7d"
            ]
        ],
        on="id_assessment",
        how="left",
        validate="many_to_one"
    )

    courses = tables["courses"].rename(columns={
        "module_presentation_length": "module_length"
    })

    df = df.merge(
        courses,
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one"
    )

    print("Dang tinh deadline mon khac...")

    df = add_other_crowding(
        df,
        tables["studentRegistration"],
        schedule
    )

    print("Dang tinh hoat dong hoc tap...")

    df = add_activity(
        df, tables["studentVle"]
    )

    print("Dang tinh lich su nop bai...")

    df = add_history(
        df, student_assessment
    )

    return df


def split_features(df):
    """Tach dac trung, nhan va nhom sinh vien."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Can DataFrame tu build_feature_table().")

    X = df[FEATURE_COLUMNS].copy()
    y = df["status"].copy()
    groups = df["id_student"].copy()

    assert not set(X.columns).intersection(LEAKY)
    assert X.index.equals(y.index) and X.index.equals(groups.index)

    return X, y, groups, LEAKY


def build_features(student_assessment, tables,
                   horizon=7):

    df = build_feature_table(
        student_assessment, tables, horizon
    )

    return split_features(df)


def check_features(df, assessments):
    """Doi chieu 5 dong voi lich nop bai goc."""

    schedule = assessments[
        assessments["assessment_type"].isin(
            ["TMA", "CMA"]
        )
        & assessments["date"].notna()
    ]

    sample = df.sample(
        n=min(5, len(df)),
        random_state=42
    )

    results = []

    for _, row in sample.iterrows():

        others = schedule[
            (schedule["code_module"] == row["code_module"])
            & (
                schedule["code_presentation"]
                == row["code_presentation"]
            )
            & (
                schedule["id_assessment"]
                != row["id_assessment"]
            )
        ]

        distance = (
            others["date"] - row["date"]
        ).abs()

        near = others[distance <= 7]

        expected = len(near)

        assert row["crowding_7d"] == expected
        assert row["crowding_14d"] == (distance <= 14).sum()

        assert np.isclose(
            row["weight_due_7d"],
            near["weight"].sum()
        )

        results.append({
            "id_student": row["id_student"],
            "id_assessment": row["id_assessment"],
            "deadline": row["date"],
            "nearby_dates": near["date"].tolist(),
            "nearby_weights": near["weight"].tolist(),
            "crowding_7d": row["crowding_7d"],
            "expected": expected,
            "weight_due_7d": row["weight_due_7d"]
        })

    pd.DataFrame(results).to_csv(
        "report/feature_checks.csv",
        index=False
    )

    print(f"Kiem tra tu dong {len(sample)} dong: OK")

if __name__ == "__main__":

    print("Dang doc du lieu NV2...")

    student_assessment = pd.read_parquet(
        "data/processed/student_assessment.parquet"
    )

    names = [
        "assessments",
        "courses",
        "studentRegistration",
        "studentVle"
    ]

    tables = {}

    for name in names:

        print("Dang doc:", name)

        if name == "studentVle":
            tables[name] = pd.read_csv(
                f"data/raw/{name}.csv",
                na_values=["?"],
                dtype={
                    "code_module": "category",
                    "code_presentation": "category",
                    "id_student": "int32",
                    "id_site": "int32",
                    "date": "int32",
                    "sum_click": "int32"
                }
            )
        else:
            tables[name] = pd.read_csv(
                f"data/raw/{name}.csv",
                na_values=["?"]
            )

    df = build_feature_table(
        student_assessment, tables
    )

    X, y, groups, leaky_cols = split_features(df)

    Path("data/processed").mkdir(
        parents=True, exist_ok=True
    )

    Path("report").mkdir(exist_ok=True)

    check_features(df, tables["assessments"])

    df.to_parquet(
        "data/processed/features.parquet",
        index=False
    )

    print("\nSo dong va dac trung:", X.shape)

    print("\nDanh sach dac trung:")
    print(X.columns.tolist())

    print("\nThong ke deadline chong nhau:")
    print(df["crowding_7d"].value_counts())

    print("\nKhong co cot cam trong X")

    print("\nDa hoan thanh tao dac trung NV3!")
