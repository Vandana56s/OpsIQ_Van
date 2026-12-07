
from backend.services.database import get_connection


def inspect_ml_data():

    with get_connection() as conn:

        print("\nAUGUST 2018 DAILY DEMAND\n")

        august = conn.execute(
            """
            SELECT
                demand_date,
                total_orders,

                ROUND(
                    AVG(total_orders) OVER (
                        ORDER BY demand_date
                        ROWS BETWEEN 6 PRECEDING
                        AND CURRENT ROW
                    ),
                    2
                ) AS rolling_7_day_mean

            FROM analytics.daily_demand

            WHERE demand_date BETWEEN
                '2018-08-01' AND '2018-08-31'

            ORDER BY demand_date
            """
        ).df()

        print(august.to_string(index=False))

        print("\nTOP 10 HIGHEST DEMAND DAYS\n")

        peaks = conn.execute(
            """
            SELECT
                demand_date,
                DAYNAME(demand_date) AS day_name,
                total_orders

            FROM analytics.daily_demand

            ORDER BY total_orders DESC,
                demand_date

            LIMIT 10
            """
        ).df()

        print(peaks.to_string(index=False))

        print("\nLOW DEMAND DAYS\n")

        low_demand = conn.execute(
            """
            SELECT
                demand_date,
                DAYNAME(demand_date) AS day_name,
                total_orders

            FROM analytics.daily_demand

            WHERE demand_date BETWEEN
                '2017-02-01' AND '2018-08-31'

                AND total_orders < 30

            ORDER BY demand_date
            """
        ).df()

        print(low_demand.to_string(index=False))

        print("\nJANUARY 2017 DAILY DEMAND\n")

        january = conn.execute(
            """
            SELECT
                demand_date,
                total_orders

            FROM analytics.daily_demand

            WHERE demand_date BETWEEN
                '2017-01-01' AND '2017-01-31'

            ORDER BY demand_date
            """
        ).df()

        print(january.to_string(index=False))


if __name__ == "__main__":

    inspect_ml_data()
