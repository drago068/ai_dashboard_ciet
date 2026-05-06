import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import numpy as np


def prepare_data(df, target_col, feature_cols):
    """Prepare features and target, encoding categorical columns as needed."""
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    label_encoders = {}
    for col in X.columns:
        if X[col].dtype == "object":
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le

    if y.dtype == "object":
        le = LabelEncoder()
        y = le.fit_transform(y.astype(str))
        label_encoders[target_col] = le

    return X, y, label_encoders


def train_model(df, target_col, feature_cols, model_type="Linear Regression"):
    """Train a model and return the model, metrics, and label encoders."""
    X, y, label_encoders = prepare_data(df, target_col, feature_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if model_type == "Linear Regression":
        model = LinearRegression()
    elif model_type == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "R² Score": round(r2_score(y_test, y_pred), 4),
        "Mean Absolute Error": round(mean_absolute_error(y_test, y_pred), 4),
        "Root Mean Squared Error": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
    }

    return model, metrics, label_encoders, feature_cols


def predict_value(model, input_dict, label_encoders, feature_cols):
    """Predict a value given user inputs."""
    input_data = {}
    for col in feature_cols:
        val = input_dict[col]
        if col in label_encoders:
            val = label_encoders[col].transform([str(val)])[0]
        input_data[col] = [val]

    input_df = pd.DataFrame(input_data)
    prediction = model.predict(input_df)[0]
    return prediction
