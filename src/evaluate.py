from sklearn.metrics import mean_absolute_error, r2_score

def evaluate(y_valid, preds):
    mae = mean_absolute_error(y_valid, preds)
    r2 = r2_score(y_valid, preds)
    return mae, r2