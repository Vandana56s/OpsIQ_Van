
from ml.dataset import (
    load_demand_data,
    validate_demand_data,
    ML_REPORTS_DIR,
)

from ml.features import (
    build_features,
    build_next_day_features,
    get_feature_target,
    FEATURE_COLUMNS,
)

from config.ml_config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    MAX_LOOKBACK,
)


def generate_features():

    history = load_demand_data()

    validate_demand_data(history)

    features = build_features(history)

    X, y = get_feature_target(features)

    expected_rows = (
        len(history) - MAX_LOOKBACK
    )

    if len(features) != expected_rows:

        raise ValueError(
            "Unexpected feature row count."
        )

    print("\nFEATURE ENGINEERING SUMMARY\n")

    print(f"Original rows: {len(history)}")

    print(f"Feature rows: {len(features)}")

    print(
        f"Warm-up rows removed: "
        f"{len(history) - len(features)}"
    )

    print(f"Number of features: {len(FEATURE_COLUMNS)}")

    print(f"X shape: {X.shape}")

    print(f"y shape: {y.shape}")

    print("\nFEATURE COLUMNS\n")

    for index, feature in enumerate(
        FEATURE_COLUMNS,
        start=1
    ):

        print(f"{index}. {feature}")

    print("\nSAMPLE FEATURE ROWS\n")

    print(
        features[
            [
                DATE_COLUMN,
                TARGET_COLUMN,
                "lag_1",
                "lag_7",
                "lag_28",
                "rolling_mean_7",
                "is_weekend"
            ]
        ].head().to_string(index=False)
    )

    print("\nMISSING FEATURE VALUES\n")

    print(X.isna().sum().to_string())

    print("\nBLACK FRIDAY OBSERVATIONS\n")

    print(
        features.loc[
            features["is_black_friday"] == 1,
            [
                DATE_COLUMN,
                TARGET_COLUMN,
                "is_black_friday",
                "lag_7",
                "rolling_mean_7"
            ]
        ].to_string(index=False)
    )

    next_features = build_next_day_features(
        history
    )

    print("\nNEXT DAY FEATURE VECTOR\n")

    print(
        next_features.T.to_string(
            header=False
        )
    )

    output_path = (
        ML_REPORTS_DIR
        / "forecast_features.csv"
    )

    features.to_csv(
        output_path,
        index=False
    )

    print(f"\nFeatures saved to: {output_path}")

    print("\nFeature engineering completed.")

    return features


if __name__ == "__main__":

    generate_features()
