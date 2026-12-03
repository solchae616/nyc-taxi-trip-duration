import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def manhattan_km(lat1, lon1, lat2, lon2):
    return haversine_km(lat1, lon1, lat2, lon1) + haversine_km(lat1, lon1, lat1, lon2)


def bearing_deg(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.degrees(np.arctan2(x, y))


def load_and_preprocess(csv_path="train.csv", sample_rows=500000):
    df = pd.read_csv(csv_path, nrows=sample_rows)
    df = df[(df["trip_duration"] >= 60) & (df["trip_duration"] <= 7200)].copy()
    df = df[
        df["pickup_latitude"].between(40.60, 40.92)
        & df["dropoff_latitude"].between(40.60, 40.92)
        & df["pickup_longitude"].between(-74.05, -73.70)
        & df["dropoff_longitude"].between(-74.05, -73.70)
    ].copy()

    pickup_dt = pd.to_datetime(df["pickup_datetime"])
    df["pickup_hour"] = pickup_dt.dt.hour
    df["pickup_dayofweek"] = pickup_dt.dt.dayofweek
    df["pickup_month"] = pickup_dt.dt.month
    df["is_weekend"] = (df["pickup_dayofweek"] >= 5).astype(int)
    df["is_rush_hour"] = df["pickup_hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)

    df["distance_km"] = haversine_km(
        df["pickup_latitude"],
        df["pickup_longitude"],
        df["dropoff_latitude"],
        df["dropoff_longitude"],
    )
    df["manhattan_km"] = manhattan_km(
        df["pickup_latitude"],
        df["pickup_longitude"],
        df["dropoff_latitude"],
        df["dropoff_longitude"],
    )
    df["bearing"] = bearing_deg(
        df["pickup_latitude"],
        df["pickup_longitude"],
        df["dropoff_latitude"],
        df["dropoff_longitude"],
    )
    df["lat_diff"] = (df["dropoff_latitude"] - df["pickup_latitude"]).abs()
    df["lon_diff"] = (df["dropoff_longitude"] - df["pickup_longitude"]).abs()
    df = df[df["distance_km"] > 0.05].copy()

    features = [
        "vendor_id",
        "passenger_count",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "pickup_hour",
        "pickup_dayofweek",
        "pickup_month",
        "is_weekend",
        "is_rush_hour",
        "distance_km",
        "manhattan_km",
        "bearing",
        "lat_diff",
        "lon_diff",
    ]
    X = df[features]
    y = df["trip_duration"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def main():
    X_train, X_test, y_train, y_test = load_and_preprocess()
    model = HistGradientBoostingRegressor(
        max_iter=600,
        learning_rate=0.08,
        max_depth=15,
        min_samples_leaf=25,
        random_state=42,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    print(f"[HistGradientBoosting] R2 Score: {r2:.4f} ({r2 * 100:.2f}%) | MAE: {mae:.1f}초")
    joblib.dump(model, "model.joblib")
    print("저장 완료 -> model.joblib")


if __name__ == "__main__":
    main()