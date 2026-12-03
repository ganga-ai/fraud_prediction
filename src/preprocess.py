from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import NUMERIC, BINARY, CATEGORICAL

def build_preprocessor(scale=True):
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="None")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ]), CATEGORICAL),
    ])