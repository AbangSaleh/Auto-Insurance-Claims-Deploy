import pandas as pd

ORDINAL_MAPPINGS = {
    "Vehicle Size": {"Small": 0, "Medsize": 1, "Large": 2},
    "Education": {
        "High School or Below": 0,
        "College": 1,
        "Bachelor": 2,
        "Master": 3,
        "Doctor": 4,
    },
    "Coverage": {"Basic": 0, "Extended": 1, "Premium": 2},
}

CATEGORICAL_COLUMNS = [
    "State Code",
    "Response",
    "EmploymentStatus",
    "Gender",
    "Location Code",
    "Marital Status",
    "Policy Type",
    "Policy",
    "Claim Reason",
    "Sales Channel",
    "Vehicle Class",
]

DROP_COLUMNS = [
    "Customer",
    "Country",
    "State",
    "Total Claim Amount",
    "Effective To Date",
]


def load_raw_data(path_or_url: str) -> pd.DataFrame:
    return pd.read_csv(path_or_url)


def _apply_ordinal_mappings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, mapping in ORDINAL_MAPPINGS.items():
        if col in df.columns:
            df[col] = df[col].replace(mapping)
    return df


def _apply_one_hot(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in CATEGORICAL_COLUMNS if c in df.columns]
    return pd.get_dummies(df, columns=cols)


def preprocess_for_training(df: pd.DataFrame):
    df = df.copy()

    for col in DROP_COLUMNS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    df = _apply_ordinal_mappings(df)
    df = _apply_one_hot(df)

    if "Claim Amount" not in df.columns:
        raise ValueError("Kolom 'Claim Amount' tidak ditemukan.")

    X = df.drop(columns=["Claim Amount"])
    y = df["Claim Amount"]
    return X, y


def preprocess_for_inference(df: pd.DataFrame, feature_columns):
    df = df.copy()

    for col in DROP_COLUMNS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    if "Claim Amount" in df.columns:
        df.drop(columns=["Claim Amount"], inplace=True)

    df = _apply_ordinal_mappings(df)
    df = _apply_one_hot(df)

    X = df.reindex(columns=feature_columns, fill_value=0)
    return X
