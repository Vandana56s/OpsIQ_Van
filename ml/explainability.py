
import pandas as pd
import plotly.express as px

from ml.features import FEATURE_COLUMNS

from ml.dataset import ML_REPORTS_DIR

from config.settings import PLOTS_DIR


def generate_feature_importance(model):

    booster = model.get_booster()

    gain_scores = booster.get_score(
        importance_type="gain"
    )

    weight_scores = booster.get_score(
        importance_type="weight"
    )

    cover_scores = booster.get_score(
        importance_type="cover"
    )

    rows = []

    for index, feature in enumerate(FEATURE_COLUMNS):

        fallback_name = f"f{index}"

        rows.append({

            "feature": feature,

            "gain": gain_scores.get(
                feature,
                gain_scores.get(fallback_name, 0)
            ),

            "weight": weight_scores.get(
                feature,
                weight_scores.get(fallback_name, 0)
            ),

            "cover": cover_scores.get(
                feature,
                cover_scores.get(fallback_name, 0)
            )
        })

    importance = pd.DataFrame(rows)

    total_gain = importance["gain"].sum()

    importance["gain_share_pct"] = (

        importance["gain"] / total_gain * 100

        if total_gain > 0 else 0.0
    )

    importance = importance.sort_values(
        "gain",
        ascending=False
    ).reset_index(drop=True)

    importance.to_csv(
        ML_REPORTS_DIR / "feature_importance.csv",
        index=False
    )

    plot_dir = PLOTS_DIR / "ml"

    plot_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fig = px.bar(
        importance.head(15).sort_values("gain"),
        x="gain_share_pct",
        y="feature",
        orientation="h",
        title="XGBoost Feature Importance",
        labels={
            "gain_share_pct": "Normalized average gain (%)",
            "feature": "Feature"
        },
        template="plotly_white"
    )

    fig.write_html(
        str(plot_dir / "feature_importance.html"),
        include_plotlyjs="directory"
    )

    print("\nTOP 10 IMPORTANT FEATURES\n")

    print(
        importance.head(10)
        .round(3)
        .to_string(index=False)
    )

    return importance
