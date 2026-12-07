
MODEL_SEARCH_SPACE = {

    "ridge": {

        "alpha": [
            0.1,
            1.0,
            10.0,
            50.0,
            100.0
        ]
    },

    "random_forest": {

        "n_estimators": [200],

        "max_depth": [4, 6, 8],

        "min_samples_leaf": [3, 5, 10]
    },

    "xgboost": {

        "n_estimators": [100, 200],

        "max_depth": [2, 3],

        "learning_rate": [0.03, 0.05],

        "reg_lambda": [5.0, 10.0]
    }
}


SEASONAL_WINDOWS = (2, 3, 4)


ENSEMBLE_WEIGHTS = (
    0.25,
    0.50,
    0.75
)
