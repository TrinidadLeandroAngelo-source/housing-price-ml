import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def get_preprocessor(X):
    low_cardinality_cols = [
        c for c in X.columns
        if X[c].nunique() < 30 and X[c].dtype == "object"
    ]

    numerical_cols = [
        c for c in X.columns
        if X[c].dtype in ['int64', 'float64']
    ]

    numerical_transformer = SimpleImputer(strategy='median')

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, low_cardinality_cols)
        ]
    )

    return preprocessor