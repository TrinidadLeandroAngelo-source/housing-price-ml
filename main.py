import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocess import get_preprocessor
from src.train import train_model
from src.evaluate import evaluate

data = pd.read_csv('data/train.csv')

X = data.drop('SalePrice', axis=1)
y = data['SalePrice']

X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2)

preprocessor = get_preprocessor(X_train)

X_train = preprocessor.fit_transform(X_train)
X_valid = preprocessor.transform(X_valid)

model = train_model(X_train, y_train, X_valid, y_valid)

preds = model.predict(X_valid)

mae, r2 = evaluate(y_valid, preds)

print("MAE:", mae)
print("R2:", r2)