
import pandas as pd
from pathlib import Path

TABLE_NAMES = [
    "courses",
    "assessments",
    "vle",
    "studentInfo",
    "studentRegistration",
    "studentAssessment",
    "studentVle"
]

KEYS = {
    "courses": ["code_module", "code_presentation"],
    "assessments": ["id_assessment"],
    "vle": ["id_site"],
    "studentInfo": [
        "code_module", "code_presentation", "id_student"
    ],
    "studentRegistration": [
        "code_module", "code_presentation", "id_student"
    ],
    "studentAssessment": [
        "id_student", "id_assessment"
    ],
    "studentVle": [
        "code_module", "code_presentation",
        "id_student", "id_site", "date"
    ]
}

def load_tables(data_dir):
    """Doc 7 bang du lieu OULAD."""

    tables = {}

    for name in TABLE_NAMES:
        path = Path(data_dir) / f"{name}.csv"

        if name == "studentVle":
            tables[name] = pd.read_csv(
                path,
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
                path,
                na_values=["?"]
            )

        print("Da doc:", name, tables[name].shape)

    return tables

def audit(tables):
    """Kiem tra chat luong du lieu."""

    column_report = []
    checks = []

    for name, df in tables.items():

        print("\n========================")
        print("Bang:", name)
        print("Kich thuoc:", df.shape)

        print("\nKieu du lieu:")
        print(df.dtypes)

        print("\nGia tri thieu:")
        print(df.isna().sum())

        duplicates = df.duplicated().sum()
        print("So dong trung:", duplicates)

        key_duplicates = df.duplicated(
            subset=KEYS[name]
        ).sum()

        print("So khoa trung:", key_duplicates)

        checks.extend([
            [name, "rows", len(df)],
            [name, "columns", len(df.columns)],
            [name, "duplicate_rows", duplicates],
            [name, "duplicate_keys", key_duplicates],
            [name, "missing_keys",
             df[KEYS[name]].isna().any(axis=1).sum()]
        ])

        for col in df.columns:
            column_report.append({
                "table": name,
                "column": col,
                "dtype": str(df[col].dtype),
                "missing": df[col].isna().sum(),
                "missing_percent":
                    df[col].isna().mean() * 100
            })

    # Kiem tra cac gia tri dac biet
    assessments = tables["assessments"]
    submissions = tables["studentAssessment"]
    registrations = tables["studentRegistration"]
    students = tables["studentInfo"]

    checks.extend([
        ["assessments", "missing_deadline",
         assessments["date"].isna().sum()],

        ["studentAssessment", "negative_submission_date",
         (submissions["date_submitted"] < 0).sum()],

        ["studentAssessment", "banked_results",
         (submissions["is_banked"] == 1).sum()],

        ["studentRegistration", "missing_unregistration",
         registrations["date_unregistration"].isna().sum()]
    ])

    # Kiem tra khoa ngoai
    invalid_assessments = (
        ~submissions["id_assessment"].isin(
            assessments["id_assessment"]
        )
    ).sum()

    checks.append([
        "studentAssessment",
        "invalid_assessment_reference",
        invalid_assessments
    ])

    # Kiem tra sinh vien co trong studentInfo
    student_keys = [
        "code_module",
        "code_presentation",
        "id_student"
    ]

    merged = submissions.merge(
        assessments[
            ["id_assessment",
             "code_module",
             "code_presentation"]
        ].drop_duplicates(),
        on="id_assessment",
        how="inner"
    )

    merged = merged.merge(
        students[student_keys].drop_duplicates(),
        on=student_keys,
        how="left",
        indicator=True
    )

    invalid_students = (
        merged["_merge"] == "left_only"
    ).sum()

    checks.append([
        "studentAssessment",
        "invalid_student_reference",
        invalid_students
    ])

    # Thong ke tong quan
    checks.extend([
        ["overview", "unique_students",
         students["id_student"].nunique()],

        ["overview", "modules",
         students["code_module"].nunique()],

        ["overview", "presentations",
         students["code_presentation"].nunique()]
    ])

    for name, count in assessments[
        "assessment_type"
    ].value_counts().items():
        checks.append([
            "assessments", f"type_{name}", count
        ])

    for name, count in students[
        "final_result"
    ].value_counts().items():
        checks.append([
            "studentInfo", f"result_{name}", count
        ])

    # Luu bao cao
    Path("report").mkdir(exist_ok=True)

    columns_df = pd.DataFrame(column_report)

    checks_df = pd.DataFrame(
        checks,
        columns=["table", "check", "value"]
    )

    columns_df.to_csv(
        "report/audit_columns.csv",
        index=False,
        encoding="utf-8-sig"
    )

    checks_df.to_csv(
        "report/audit_checks.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nTHONG KE TONG HOP:")
    print(checks_df.to_string(index=False))

    print("\nDa luu bao cao vao thu muc report!")

if __name__ == "__main__":
    tables = load_tables("data/raw")
    audit(tables)
