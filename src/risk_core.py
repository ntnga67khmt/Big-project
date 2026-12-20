"""NV6: Loi phan tich rui ro, dung chung cho sinh vien va phan mem."""
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

LEVELS = ["THẤP", "TRUNG BÌNH", "CAO", "NGHIÊM TRỌNG"]
BANDS = ["thap", "vua", "cao"]
MATRIX = {
    ("thap", "thap"): "THẤP", ("thap", "vua"): "THẤP",
    ("thap", "cao"): "TRUNG BÌNH", ("vua", "thap"): "THẤP",
    ("vua", "vua"): "TRUNG BÌNH", ("vua", "cao"): "CAO",
    ("cao", "thap"): "TRUNG BÌNH", ("cao", "vua"): "CAO",
    ("cao", "cao"): "NGHIÊM TRỌNG"
}
P_THRESHOLDS = (.2, .5)
IMPACT_THRESHOLDS = (1., 3.)


class RiskDomain(ABC):
    """Giao dien chung cho cac linh vuc."""
    @property
    @abstractmethod
    def name(self):
        pass

    @abstractmethod
    def load_data(self):
        pass

    @abstractmethod
    def build_features(self, df):
        pass

    @abstractmethod
    def label(self, df):
        pass

    @abstractmethod
    def impact(self, df):
        pass

    @abstractmethod
    def mitigation_options(self):
        pass


def expected_loss(weight, p_missing, p_late, mean_ontime, late_penalty):
    """Diem phan tram mat ky vong; ho tro so va Series."""
    return weight / 100 * (p_missing * mean_ontime + p_late * late_penalty)


def risk_level(p_level, impact_level):
    """Tra muc rui ro theo ma tran 3x3 trong de bai."""
    return MATRIX[(p_level, impact_level)]


def band(values, thresholds):
    """Moc bang nguong duoc xep vao muc cao hon."""
    low, high = thresholds
    if not low < high:
        raise ValueError("Nguong thap phai nho hon nguong cao.")
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Gia tri phan loai khong hop le.")
    return np.select([values < low, values < high],
                     ["thap", "vua"], default="cao")


def classify(df, p_thresholds=P_THRESHOLDS, impact_thresholds=IMPACT_THRESHOLDS):
    """Nhan bang co p_risk va expected_loss, bo sung muc rui ro."""
    out = df.copy()
    if not out["p_risk"].between(0, 1).all():
        raise ValueError("p_risk phai nam trong [0,1].")
    if not out["expected_loss"].ge(0).all():
        raise ValueError("expected_loss phai khong am.")
    out["p_level"] = band(out["p_risk"], p_thresholds)
    out["impact_level"] = band(out["expected_loss"], impact_thresholds)
    out["risk_level"] = [risk_level(p, i) for p, i in
                         zip(out["p_level"], out["impact_level"])]
    return out


def risk_matrix(df):
    """Dem so cap viec trong tung o, ke ca o rong."""
    return (pd.crosstab(df["p_level"], df["impact_level"])
            .reindex(index=BANDS, columns=BANDS, fill_value=0))


def summarize(df, group):
    """Tong hop chi so theo mot hoac nhieu cot."""
    agg = {
        "n": ("p_risk", "size"),
        "mean_probability": ("p_risk", "mean"),
        "mean_loss": ("expected_loss", "mean"),
        "total_loss": ("expected_loss", "sum")
    }
    if "actual_risk" in df:
        agg["actual_rate"] = ("actual_risk", "mean")
    return df.groupby(group, observed=True, dropna=False).agg(**agg).reset_index()


def summarize_week(df, week_col="week", group=None):
    """Dung cot tuan do linh vuc tu tinh; khong gia dinh ngay thang."""
    keys = ([group] if isinstance(group, str) else list(group or [])) + [week_col]
    return summarize(df, keys)


def mitigation(before, after):
    """So sanh hai kich ban tren cung tap viec (what-if, khong phai nhan qua)."""
    if len(before) != len(after) or len(before) == 0:
        raise ValueError("Hai kich ban phai co cung so viec va khong rong.")
    p1, p2 = before.p_risk.mean(), after.p_risk.mean()
    e1, e2 = before.expected_loss.mean(), after.expected_loss.mean()
    return {"before_p": p1, "after_p": p2, "delta_p": p1-p2,
            "before_loss": e1, "after_loss": e2, "delta_loss": e1-e2}
