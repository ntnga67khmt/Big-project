
import numpy
import pandas as pd
import scipy
import matplotlib
import seaborn
import sklearn
import joblib
import pytest
import streamlit
import jupyter
import pyarrow

print("Kiem tra thu vien: OK")

names = [
    "courses",
    "assessments",
    "vle",
    "studentInfo",
    "studentRegistration",
    "studentAssessment",
    "studentVle"
]

for name in names:
    path = f"data/raw/{name}.csv"
    df = pd.read_csv(path, nrows=5, na_values=["?"])

    print(name, ": OK")
    print(df.head())
    print("--------------------")

print("Da doc thanh cong 7 bang du lieu!")
