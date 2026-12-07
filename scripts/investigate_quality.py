
from backend.services.database import get_connection


def investigate_delivery_issues():

    with get_connection() as conn:

        result = conn.execute(
            """
            SELECT
                order_id,
                order_status,
                order_purchase_timestamp,
                order_approved_at,
                order_delivered_carrier_date,
                order_delivered_customer_date,
                order_estimated_delivery_date

            FROM raw.orders

            WHERE order_status = 'delivered'
                AND order_delivered_customer_date IS NULL
            """
        ).df()

        print("\nProblematic delivered orders:")
        print(result.to_string(index=False))

        print(f"\nTotal problematic orders: {len(result)}")


if __name__ == "__main__":

    investigate_delivery_issues()
