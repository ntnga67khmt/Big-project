
import pandas as pd
import numpy as np
from pathlib import Path


def build_student_assessment(tables):
    """Xay dung bang sinh vien - bai tap."""

    assessments = tables["assessments"].copy()
    students = tables["studentInfo"].copy()
    registrations = tables["studentRegistration"].copy()
    submissions = tables["studentAssessment"].copy()

    # Chi lay TMA va CMA co han nop
    assessments = assessments[
        assessments["assessment_type"].isin(["TMA", "CMA"])
        & assessments["date"].notna()
    ]

    # Noi sinh vien voi bai tap
    df = students.merge(
        assessments,
        on=["code_module", "code_presentation"],
        how="inner"
    )

    print("So cap ban dau:", len(df))

    # Noi voi bang dang ky
    df = df.merge(
        registrations,
        on=[
            "code_module",
            "code_presentation",
            "id_student"
        ],
        how="left",
        validate="many_to_one"
    )

    # Loai sinh vien huy dang ky truoc hoac dung han
    withdrawn = (
        df["date_unregistration"].notna()
        & (df["date_unregistration"] <= df["date"])
    )

    print("So cap bi loai do huy dang ky:",
          withdrawn.sum())

    df = df[~withdrawn].copy()

    # Loai cac cap co ket qua chuyen tu ky truoc
    keys = ["id_student", "id_assessment"]

    banked = submissions.loc[
        submissions["is_banked"] == 1,
        keys
    ].drop_duplicates()

    df = df.merge(
        banked.assign(banked_flag=1),
        on=keys,
        how="left"
    )

    print("So cap chuyen diem bi loai:",
          df["banked_flag"].notna().sum())

    df = df[df["banked_flag"].isna()].copy()
    df = df.drop(columns=["banked_flag"])

    submissions = submissions[
        submissions["is_banked"] != 1
    ]

    # Noi voi bang nop bai
    df = df.merge(
        submissions,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    # Tao dieu kien gan nhan
    conditions = [
        df["date_submitted"].isna(),
        df["date_submitted"] <= df["date"],
        df["date_submitted"] > df["date"]
    ]

    choices = [
        "NOT_SUBMITTED",
        "ON_TIME",
        "LATE"
    ]

    df["status"] = np.select(
        conditions,
        choices,
        default="UNKNOWN"
    )

    # Tinh so ngay tre
    df["lateness_days"] = (
        df["date_submitted"] - df["date"]
    )

    # Kiem tra khoa trung
    assert not df.duplicated(keys).any()
    assert not df["status"].eq("UNKNOWN").any()

    return df

if __name__ == "__main__":

    names = [
        "assessments",
        "studentInfo",
        "studentRegistration",
        "studentAssessment"
    ]

    tables = {}

    for name in names:
        tables[name] = pd.read_csv(
            f"data/raw/{name}.csv",
            na_values=["?"]
        )

    df = build_student_assessment(tables)

    print("\nTong so cap hop le:", len(df))

    print("\nPhan bo trang thai:")
    print(df["status"].value_counts())

    print("\nTy le phan tram:")
    print(
        df["status"].value_counts(
            normalize=True
        ) * 100
    )

    print("\nPhan bo theo module:")

    summary = pd.crosstab(
        df["code_module"],
        df["status"]
    )

    print(summary)

    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("report").mkdir(exist_ok=True)

    df.to_parquet(
        "data/processed/student_assessment.parquet",
        index=False
    )

    summary.to_csv(
        "report/status_by_module.csv"
    )

    print("\nDa luu du lieu NV2 thanh cong!")
