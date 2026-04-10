from xgboost import XGBRegressor

def train_model(X_train, y_train, X_valid, y_valid):
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        random_state=0
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=False
    )

    return model