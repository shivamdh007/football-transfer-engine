import pandas as pd

from app.config import DATA_PATH


def recommend_players(
    position,
    budget,
    max_age,
    injury_safe=True
):

    df = pd.read_csv(DATA_PATH)

    filtered = df[
        (df["position"] == position) &
        (df["market_value_million_eur"] <= budget) &
        (df["age"] <= max_age)
    ]

    if injury_safe:
        filtered = filtered[
            filtered["injury_prone"] == "No"
        ]

    filtered["fit_score"] = (
        filtered["overall_rating"] * 0.6 +
        filtered["potential_rating"] * 0.4
    )

    top = (
        filtered
        .sort_values(
            "fit_score",
            ascending=False
        )
        .head(5)
    )

    return top[
        [
            "player_name",
            "club",
            "market_value_million_eur",
            "fit_score"
        ]
    ].to_dict(
        orient="records"
    )