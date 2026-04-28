import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder


# Paths
DATA_PATH="data/fifa_player_performance_market_value.csv"
MODEL_PATH = "models/risk_model.pkl"


def train_risk_model():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Convert Yes/No to numeric
    df["injury_prone"] = df["injury_prone"].map({
        "Yes": 1,
        "No": 0
    })

    # Features
    features = [
        "age",
        "overall_rating",
        "potential_rating",
        "goals",
        "assists",
        "contract_years_left",
        "injury_prone"
    ]

    X = df[features]

    # Encode target labels
    encoder = LabelEncoder()

    y = encoder.fit_transform(
        df["transfer_risk_level"]
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Model
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate
    preds = model.predict(X_test)

    print(
        classification_report(
            y_test,
            preds
        )
    )

    # Save model + label encoder
    joblib.dump(
        {
            "model": model,
            "encoder": encoder
        },
        MODEL_PATH
    )

    print("Risk model saved successfully.")


if __name__ == "__main__":
    train_risk_model()