import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# Paths
DATA_PATH="data/fifa_player_performance_market_value.csv"
MODEL_PATH = "models/value_model.pkl"


def train_model():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Convert Yes/No to numeric
    df["injury_prone"] = df["injury_prone"].map({
        "Yes":1,
        "No":0
    })

    # Features for valuation model
    features = [
        "age",
        "overall_rating",
        "potential_rating",
        "matches_played",
        "goals",
        "assists",
        "minutes_played",
        "contract_years_left",
        "injury_prone"
    ]

    X = df[features]

    # Target variable
    y = df["market_value_million_eur"]

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Model
    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    # Evaluate
    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    print(f"MAE: {mae}")

    # Save model
    joblib.dump(
        model,
        MODEL_PATH
    )

    print("Value model saved successfully.")


if __name__ == "__main__":
    train_model()