
import json
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from backend.services.database import get_connection
from config.settings import PLOTS_DIR, REPORTS_DIR


EDA_PLOTS_DIR = PLOTS_DIR / "eda"
EDA_REPORTS_DIR = REPORTS_DIR / "eda"


EDA_PLOTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EDA_REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def run_query(conn, query: str) -> pd.DataFrame:
    """Execute a SQL query and return a DataFrame."""

    return conn.execute(query).df()


def save_chart(fig, filename: str):
    """Save an interactive Plotly chart."""

    fig.update_layout(
        template="plotly_white",
        font=dict(size=13),
        margin=dict(l=50, r=30, t=70, b=50)
    )

    path = EDA_PLOTS_DIR / f"{filename}.html"

    fig.write_html(
        str(path),
        include_plotlyjs="directory"
    )

    print(f"Chart saved: {filename}.html")


def save_report(df: pd.DataFrame, filename: str):
    """Save analytical results as CSV."""

    path = EDA_REPORTS_DIR / f"{filename}.csv"

    df.to_csv(
        path,
        index=False
    )

    print(f"Report saved: {filename}.csv")

def analyze_temporal_coverage(conn):

    df = run_query(
        conn,
        """
        SELECT
            CAST(
                DATE_TRUNC('month', demand_date)
                AS DATE
            ) AS month,

            COUNT(*) AS calendar_days,

            COUNT(*) FILTER (
                WHERE total_orders > 0
            ) AS active_days,

            SUM(total_orders) AS total_orders,

            ROUND(
                AVG(total_orders),
                2
            ) AS average_daily_orders,

            MIN(total_orders) AS minimum_daily_orders,

            MAX(total_orders) AS maximum_daily_orders

        FROM analytics.daily_demand

        GROUP BY 1

        ORDER BY 1
        """
    )

    df["month"] = pd.to_datetime(df["month"])

    df["days_in_month"] = (
        df["month"].dt.days_in_month
    )

    df["active_day_percentage"] = (
        df["active_days"]
        / df["days_in_month"]
        * 100
    ).round(2)

    df["complete_calendar_month"] = (
        df["calendar_days"]
        == df["days_in_month"]
    )

    print("\nTEMPORAL COVERAGE\n")

    print(df.to_string(index=False))

    save_report(
        df,
        "temporal_coverage"
    )

    fig = px.bar(
        df,
        x="month",
        y="total_orders",
        color="active_day_percentage",
        color_continuous_scale="Blues",
        title="Monthly Order Volume and Data Coverage",
        hover_data=[
            "active_days",
            "calendar_days",
            "complete_calendar_month"
        ]
    )

    save_chart(
        fig,
        "01_temporal_coverage"
    )

    return df

def analyze_daily_demand(conn):

    df = run_query(
        conn,
        """
        SELECT
            demand_date,
            total_orders,
            delivered_orders,
            cancelled_orders,
            gmv

        FROM analytics.daily_demand

        ORDER BY demand_date
        """
    )

    df["demand_date"] = pd.to_datetime(
        df["demand_date"]
    )

    df["rolling_7_day_mean"] = (
        df["total_orders"]
        .rolling(window=7, min_periods=7)
        .mean()
    )

    df["rolling_30_day_mean"] = (
        df["total_orders"]
        .rolling(window=30, min_periods=30)
        .mean()
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["demand_date"],
            y=df["total_orders"],
            name="Daily Orders",
            mode="lines",
            opacity=0.45
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["demand_date"],
            y=df["rolling_7_day_mean"],
            name="7-Day Moving Average",
            mode="lines"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["demand_date"],
            y=df["rolling_30_day_mean"],
            name="30-Day Moving Average",
            mode="lines"
        )
    )

    fig.update_layout(
        title="Daily Demand and Moving Averages",
        xaxis_title="Date",
        yaxis_title="Number of Orders",
        hovermode="x unified"
    )

    save_chart(
        fig,
        "02_daily_demand"
    )

    save_report(
        df,
        "daily_demand"
    )

    print("\nDAILY DEMAND STATISTICS\n")

    print(df["total_orders"].describe())

    return df

def analyze_seasonality(conn):

    weekly = run_query(
        conn,
        """
        SELECT
            DAYOFWEEK(demand_date) AS day_number,

            DAYNAME(demand_date) AS day_name,

            ROUND(
                AVG(total_orders),
                2
            ) AS average_orders,

            SUM(total_orders) AS total_orders

        FROM analytics.daily_demand

        GROUP BY 1, 2

        ORDER BY 1
        """
    )

    day_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    fig = px.bar(
        weekly,
        x="day_name",
        y="average_orders",
        category_orders={
            "day_name": day_order
        },
        title="Average Demand by Day of Week",
        labels={
            "day_name": "Day",
            "average_orders": "Average Orders"
        }
    )

    save_chart(
        fig,
        "03_weekly_seasonality"
    )

    save_report(
        weekly,
        "weekly_seasonality"
    )

    hourly = run_query(
        conn,
        """
        SELECT
            DAYNAME(purchase_timestamp)
                AS day_name,

            EXTRACT(
                HOUR FROM purchase_timestamp
            ) AS purchase_hour,

            COUNT(*) AS total_orders

        FROM analytics.order_summary

        WHERE purchase_timestamp IS NOT NULL

        GROUP BY 1, 2
        """
    )

    heatmap_data = hourly.pivot(
        index="day_name",
        columns="purchase_hour",
        values="total_orders"
    )

    heatmap_data = heatmap_data.reindex(
        index=day_order,
        columns=range(24)
    ).fillna(0)

    fig = px.imshow(
        heatmap_data,
        aspect="auto",
        color_continuous_scale="Blues",
        labels={
            "x": "Hour of Day",
            "y": "Day of Week",
            "color": "Total Orders"
        },
        title="Order Demand Heatmap"
    )

    save_chart(
        fig,
        "04_hourly_demand_heatmap"
    )

    save_report(
        hourly,
        "hourly_demand"
    )

    print("\nWEEKLY SEASONALITY\n")

    print(weekly.to_string(index=False))

    return weekly

def analyze_monthly_performance(conn):

    df = run_query(
        conn,
        """
        SELECT *
        FROM analytics.monthly_kpis
        ORDER BY month
        """
    )

    df["month"] = pd.to_datetime(
        df["month"]
    )

    fig = px.bar(
        df,
        x="month",
        y="gmv",
        title="Monthly Gross Merchandise Value",
        labels={
            "gmv": "GMV (BRL)",
            "month": "Month"
        },
        hover_data=[
            "total_orders",
            "average_order_value",
            "gmv_growth_pct"
        ]
    )

    save_chart(
        fig,
        "05_monthly_gmv"
    )

    fig = px.line(
        df,
        x="month",
        y="average_order_value",
        markers=True,
        title="Monthly Average Order Value",
        labels={
            "average_order_value": "AOV (BRL)"
        }
    )

    save_chart(
        fig,
        "06_monthly_aov"
    )

    fig = px.line(
        df,
        x="month",
        y="cancellation_rate",
        markers=True,
        title="Monthly Cancellation Rate",
        labels={
            "cancellation_rate": "Cancellation Rate (%)"
        }
    )

    save_chart(
        fig,
        "07_cancellation_trend"
    )

    save_report(
        df,
        "monthly_performance"
    )

    return df

def analyze_delivery_performance(conn):

    delivery = run_query(
        conn,
        """
        SELECT
            order_id,
            delivery_days,
            delivery_delay_days,
            average_review_score,
            is_late_delivery

        FROM analytics.order_summary

        WHERE valid_delivery_record = TRUE
        """
    )

    fig = px.histogram(
        delivery,
        x="delivery_days",
        nbins=60,
        title="Distribution of Delivery Duration",
        labels={
            "delivery_days": "Delivery Days"
        }
    )

    save_chart(
        fig,
        "08_delivery_distribution"
    )

    review_analysis = run_query(
        conn,
        """
        SELECT
            CASE
                WHEN is_late_delivery
                THEN 'Late'
                ELSE 'On Time or Early'
            END AS delivery_status,

            COUNT(*) AS reviewed_orders,

            ROUND(
                AVG(average_review_score),
                2
            ) AS average_review_score

        FROM analytics.order_summary

        WHERE is_late_delivery IS NOT NULL
            AND average_review_score IS NOT NULL

        GROUP BY 1
        """
    )

    fig = px.bar(
        review_analysis,
        x="delivery_status",
        y="average_review_score",
        color="delivery_status",
        text="average_review_score",
        title="Customer Satisfaction vs Delivery Status"
    )

    fig.update_yaxes(range=[0, 5])

    save_chart(
        fig,
        "09_delivery_vs_satisfaction"
    )

    save_report(
        review_analysis,
        "delivery_vs_satisfaction"
    )

    print("\nDELIVERY AND CUSTOMER SATISFACTION\n")

    print(review_analysis.to_string(index=False))

    return review_analysis

def analyze_categories_and_regions(conn):

    categories = run_query(
        conn,
        """
        SELECT *
        FROM analytics.category_performance
        ORDER BY gmv DESC NULLS LAST
        """
    )

    categories["gmv_share_pct"] = (
        categories["gmv"]
        / categories["gmv"].sum()
        * 100
    ).round(2)

    top_categories = categories.head(15)

    fig = px.bar(
        top_categories,
        x="gmv",
        y="category",
        orientation="h",
        title="Top 15 Product Categories by GMV",
        hover_data=[
            "total_orders",
            "gmv_share_pct"
        ]
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    save_chart(
        fig,
        "10_category_performance"
    )

    save_report(
        categories,
        "category_performance"
    )

    regions = run_query(
        conn,
        """
        SELECT *
        FROM analytics.regional_performance
        ORDER BY gmv DESC NULLS LAST
        """
    )

    fig = px.bar(
        regions,
        x="customer_state",
        y="gmv",
        title="GMV by Customer State",
        hover_data=[
            "total_orders",
            "cancellation_rate",
            "average_delivery_days",
            "late_delivery_rate"
        ]
    )

    save_chart(
        fig,
        "11_regional_performance"
    )

    save_report(
        regions,
        "regional_performance"
    )

    return categories, regions

def analyze_customer_retention(conn):

    df = run_query(
        conn,
        """
        SELECT
            COUNT(*) AS total_customers,

            COUNT(*) FILTER (
                WHERE is_repeat_customer
            ) AS repeat_customers,

            COUNT(*) FILTER (
                WHERE NOT is_repeat_customer
            ) AS single_order_customers,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE is_repeat_customer
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS repeat_customer_rate

        FROM analytics.customer_metrics
        """
    )

    chart_data = pd.DataFrame({
        "customer_type": [
            "Single Order",
            "Repeat Customer"
        ],
        "customers": [
            df["single_order_customers"].iloc[0],
            df["repeat_customers"].iloc[0]
        ]
    })

    fig = px.pie(
        chart_data,
        names="customer_type",
        values="customers",
        hole=0.5,
        title="Customer Repeat Purchase Distribution"
    )

    save_chart(
        fig,
        "12_customer_retention"
    )

    save_report(
        df,
        "customer_retention"
    )

    print("\nCUSTOMER RETENTION\n")

    print(df.to_string(index=False))

    return df

def generate_business_summary(conn):

    kpis = run_query(
        conn,
        """
        SELECT
            COUNT(*) AS total_orders,

            COUNT(*) FILTER (
                WHERE is_delivered
            ) AS delivered_orders,

            COUNT(*) FILTER (
                WHERE is_cancelled
            ) AS cancelled_orders,

            SUM(delivered_gmv) AS total_gmv,

            ROUND(
                SUM(delivered_gmv)
                / NULLIF(
                    COUNT(*) FILTER (
                        WHERE is_delivered
                            AND merchandise_value
                                IS NOT NULL
                    ),
                    0
                ),
                2
            ) AS average_order_value,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE is_cancelled
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS cancellation_rate,

            ROUND(
                AVG(delivery_days),
                2
            ) AS average_delivery_days,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE is_late_delivery = TRUE
                ) / NULLIF(
                    COUNT(is_late_delivery),
                    0
                ),
                2
            ) AS late_delivery_rate,

            ROUND(
                AVG(average_review_score),
                2
            ) AS average_review_score

        FROM analytics.order_summary
        """
    )

    top_categories = run_query(
        conn,
        """
        SELECT category, gmv

        FROM analytics.category_performance

        ORDER BY gmv DESC NULLS LAST

        LIMIT 5
        """
    )

    top_regions = run_query(
        conn,
        """
        SELECT customer_state, gmv

        FROM analytics.regional_performance

        ORDER BY gmv DESC NULLS LAST

        LIMIT 5
        """
    )

    summary = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "currency": "BRL",

        "data_source": "Olist historical dataset",

        "business_kpis": json.loads(
            kpis.to_json(orient="records")
        )[0],

        "top_categories": json.loads(
            top_categories.to_json(
                orient="records"
            )
        ),

        "top_regions": json.loads(
            top_regions.to_json(
                orient="records"
            )
        )
    }

    path = (
        EDA_REPORTS_DIR
        / "business_summary.json"
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nBUSINESS SUMMARY\n")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    return summary

def run_eda():

    print("\nStarting OpsIQ EDA Pipeline...\n")

    with get_connection() as conn:

        analyze_temporal_coverage(conn)

        analyze_daily_demand(conn)

        analyze_seasonality(conn)

        analyze_monthly_performance(conn)

        analyze_delivery_performance(conn)

        analyze_categories_and_regions(conn)

        analyze_customer_retention(conn)

        generate_business_summary(conn)

    print("\nEDA completed successfully.")

    print(f"Charts: {EDA_PLOTS_DIR}")

    print(f"Reports: {EDA_REPORTS_DIR}")


if __name__ == "__main__":

    run_eda()
