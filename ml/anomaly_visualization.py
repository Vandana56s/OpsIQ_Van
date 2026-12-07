
import pandas as pd

import plotly.express as px

import plotly.graph_objects as go

from config.settings import PLOTS_DIR

from config.anomaly_config import (
    MONITORED_METRICS,
)

from ml.anomaly_dataset import (
    ANOMALY_REPORTS_DIR,
)


ANOMALY_PLOTS_DIR = (
    PLOTS_DIR / "anomalies"
)

ANOMALY_PLOTS_DIR.mkdir(

    parents=True,

    exist_ok=True
)


def save_chart(fig, filename):

    fig.update_layout(

        template="plotly_white",

        font=dict(size=13),

        hovermode="closest"
    )

    path = ANOMALY_PLOTS_DIR / filename

    fig.write_html(

        str(path),

        include_plotlyjs="directory"
    )

    print(f"Chart saved: {path.name}")


def plot_statistical_anomalies(scores, metric):

    data = scores.loc[

        scores["metric"] == metric

    ].sort_values("demand_date")

    events = data.loc[
        data["is_anomaly"]
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatter(

        x=data["demand_date"],

        y=data["upper_bound"],

        mode="lines",

        line=dict(width=0),

        showlegend=False,

        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter(

        x=data["demand_date"],

        y=data["lower_bound"],

        mode="lines",

        fill="tonexty",

        fillcolor="rgba(100,149,237,0.15)",

        line=dict(width=0),

        name="Statistical bounds"
    ))

    fig.add_trace(go.Scatter(

        x=data["demand_date"],

        y=data["expected_value"],

        mode="lines",

        name="Expected value",

        line=dict(dash="dash")
    ))

    fig.add_trace(go.Scatter(

        x=data["demand_date"],

        y=data["actual_value"],

        mode="lines",

        name="Actual value"
    ))

    fig.add_trace(go.Scatter(

        x=events["demand_date"],

        y=events["actual_value"],

        mode="markers",

        name="Anomaly",

        marker=dict(

            color="red",

            size=8
        ),

        customdata=events[
            ["z_score", "severity"]
        ],

        hovertemplate=(

            "Date: %{x}<br>"

            "Actual: %{y:.2f}<br>"

            "Z-score: %{customdata[0]:.2f}<br>"

            "Severity: %{customdata[1]}"

            "<extra></extra>"
        )
    ))

    fig.update_layout(

        title=f"Statistical Anomalies: {metric}",

        xaxis_title="Date",

        yaxis_title=metric
    )

    save_chart(

        fig,

        f"statistical_{metric}.html"
    )


def plot_isolation_scores(scores):

    data = scores.loc[
        scores["is_scorable"]
    ].copy()

    data["status"] = data["is_anomaly"].map({

        True: "Anomaly",

        False: "Normal"
    })

    fig = px.scatter(

        data,

        x="demand_date",

        y="decision_score",

        color="status",

        color_discrete_map={

            "Anomaly": "red",

            "Normal": "steelblue"
        },

        hover_data=[

            "anomaly_score",

            "training_samples"
        ],

        title="Isolation Forest Decision Scores"
    )

    fig.add_hline(

        y=0,

        line_dash="dash",

        annotation_text="Decision threshold"
    )

    save_chart(

        fig,

        "isolation_forest_scores.html"
    )


def plot_detection_comparison(comparison):

    counts = (

        comparison["detection_status"]

        .value_counts()

        .rename_axis("status")

        .reset_index(name="days")
    )

    fig = px.bar(

        counts,

        x="status",

        y="days",

        color="status",

        text="days",

        title="Detection Method Comparison"
    )

    save_chart(

        fig,

        "detection_comparison.html"
    )


def plot_evaluation_metrics(summary):

    data = summary.melt(

        id_vars=["method"],

        value_vars=[

            "precision",

            "recall",

            "f1_score"
        ],

        var_name="metric",

        value_name="score"
    )

    fig = px.bar(

        data,

        x="method",

        y="score",

        color="metric",

        barmode="group",

        title="Synthetic Anomaly Evaluation"
    )

    fig.update_yaxes(

        range=[0, 1.05],

        tickformat=".0%"
    )

    save_chart(

        fig,

        "synthetic_evaluation_metrics.html"
    )


def plot_scenario_recall(summary):

    matrix = summary.pivot(

        index="scenario",

        columns="method",

        values="recall"
    )

    fig = px.imshow(

        matrix,

        text_auto=".0%",

        aspect="auto",

        zmin=0,

        zmax=1,

        color_continuous_scale="Blues",

        title="Detection Recall by Synthetic Scenario"
    )

    save_chart(

        fig,

        "synthetic_scenario_recall.html"
    )

def run_anomaly_visualization():

    statistical = pd.read_csv(

        ANOMALY_REPORTS_DIR
        / "statistical_anomaly_scores.csv",

        parse_dates=["demand_date"]
    )

    isolation = pd.read_csv(

        ANOMALY_REPORTS_DIR
        / "isolation_scores.csv",

        parse_dates=["demand_date"]
    )

    comparison = pd.read_csv(

        ANOMALY_REPORTS_DIR
        / "detection_comparison.csv"
    )

    evaluation = pd.read_csv(

        ANOMALY_REPORTS_DIR
        / "anomaly_evaluation_metrics.csv"
    )

    scenario_summary = pd.read_csv(

        ANOMALY_REPORTS_DIR
        / "anomaly_scenario_metrics.csv"
    )

    for metric in MONITORED_METRICS:

        plot_statistical_anomalies(

            statistical,

            metric
        )

    plot_isolation_scores(isolation)

    plot_detection_comparison(comparison)

    plot_evaluation_metrics(evaluation)

    plot_scenario_recall(scenario_summary)

    print(

        f"\nAll anomaly plots saved to: "

        f"{ANOMALY_PLOTS_DIR}"
    )


if __name__ == "__main__":

    run_anomaly_visualization()
