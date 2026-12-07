
import json
from datetime import datetime, timezone

from backend.services.database import get_connection
from config.settings import REPORTS_DIR


def quote_identifier(name: str) -> str:
    """Safely quote a SQL identifier."""

    return '"' + name.replace('"', '""') + '"'


def profile_table(conn, table_name: str) -> dict:
    """Generate a data quality profile for one table."""

    table = f"raw.{quote_identifier(table_name)}"

    total_rows = conn.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    columns = conn.execute(
        f"DESCRIBE {table}"
    ).fetchall()

    duplicate_rows = conn.execute(
        f"""
        SELECT COUNT(*) - (
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT *
                FROM {table}
            ) AS distinct_rows
        )
        FROM {table}
        """
    ).fetchone()[0]

    profile = {
        "table_name": table_name,
        "total_rows": total_rows,
        "total_columns": len(columns),
        "duplicate_rows": duplicate_rows,
        "columns": [],
    }

    for column in columns:

        column_name = column[0]
        data_type = column[1]

        identifier = quote_identifier(column_name)

        null_count, unique_count = conn.execute(
            f"""
            SELECT
                COUNT(*) - COUNT({identifier}),
                COUNT(DISTINCT {identifier})
            FROM {table}
            """
        ).fetchone()

        null_percentage = (
            null_count / total_rows * 100
            if total_rows > 0
            else 0
        )

        profile["columns"].append({
            "column_name": column_name,
            "data_type": data_type,
            "null_count": null_count,
            "null_percentage": round(null_percentage, 4),
            "unique_count": unique_count,
        })

    return profile

PRIMARY_KEYS = {
    "orders": ["order_id"],
    "customers": ["customer_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "order_items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "category_translation": ["product_category_name"],
}


def check_primary_keys(conn) -> list:

    results = []

    for table, keys in PRIMARY_KEYS.items():

        key_columns = ", ".join(
            quote_identifier(key) for key in keys
        )

        null_condition = " OR ".join(
            f"{quote_identifier(key)} IS NULL"
            for key in keys
        )

        duplicate_groups = conn.execute(
            f"""
            SELECT COUNT(*)
            FROM (
                SELECT {key_columns}
                FROM raw.{quote_identifier(table)}
                GROUP BY {key_columns}
                HAVING COUNT(*) > 1
            ) AS duplicates
            """
        ).fetchone()[0]

        null_keys = conn.execute(
            f"""
            SELECT COUNT(*)
            FROM raw.{quote_identifier(table)}
            WHERE {null_condition}
            """
        ).fetchone()[0]

        results.append({
            "table": table,
            "primary_key": keys,
            "duplicate_key_groups": duplicate_groups,
            "null_keys": null_keys,
            "passed": (
                duplicate_groups == 0
                and null_keys == 0
            ),
        })

    return results

FOREIGN_KEYS = [
    ("orders", "customer_id",
     "customers", "customer_id"),

    ("order_items", "order_id",
     "orders", "order_id"),

    ("order_items", "product_id",
     "products", "product_id"),

    ("order_items", "seller_id",
     "sellers", "seller_id"),

    ("payments", "order_id",
     "orders", "order_id"),

    ("reviews", "order_id",
     "orders", "order_id"),
]


def check_foreign_keys(conn) -> list:

    results = []

    for child, child_key, parent, parent_key in FOREIGN_KEYS:

        orphan_count = conn.execute(
            f"""
            SELECT COUNT(*)
            FROM raw.{child} AS c

            LEFT JOIN raw.{parent} AS p

                ON c.{child_key} = p.{parent_key}

            WHERE c.{child_key} IS NOT NULL
                AND p.{parent_key} IS NULL
            """
        ).fetchone()[0]

        results.append({
            "child_table": child,
            "child_key": child_key,
            "parent_table": parent,
            "parent_key": parent_key,
            "orphan_records": orphan_count,
            "passed": orphan_count == 0,
        })

    return results

BUSINESS_RULES = {
    "invalid_review_scores": """
        SELECT COUNT(*)
        FROM raw.reviews
        WHERE review_score IS NULL
            OR review_score NOT BETWEEN 1 AND 5
    """,

    "negative_item_prices": """
        SELECT COUNT(*)
        FROM raw.order_items
        WHERE price < 0
    """,

    "negative_freight_values": """
        SELECT COUNT(*)
        FROM raw.order_items
        WHERE freight_value < 0
    """,

    "negative_payment_values": """
        SELECT COUNT(*)
        FROM raw.payments
        WHERE payment_value < 0
    """,

    "delivery_before_purchase": """
        SELECT COUNT(*)
        FROM raw.orders
        WHERE order_delivered_customer_date
            < order_purchase_timestamp
    """,

    "delivered_without_delivery_date": """
        SELECT COUNT(*)
        FROM raw.orders
        WHERE order_status = 'delivered'
            AND order_delivered_customer_date IS NULL
    """,

    "approval_before_purchase": """
        SELECT COUNT(*)
        FROM raw.orders
        WHERE order_approved_at
            < order_purchase_timestamp
    """,

    "missing_purchase_timestamp": """
        SELECT COUNT(*)
        FROM raw.orders
        WHERE order_purchase_timestamp IS NULL
    """,

    "invalid_order_status": """
        SELECT COUNT(*)
        FROM raw.orders
        WHERE order_status IS NULL
            OR order_status NOT IN (
                'delivered',
                'shipped',
                'canceled',
                'unavailable',
                'invoiced',
                'processing',
                'created',
                'approved'
            )
    """,
}


def check_business_rules(conn) -> list:

    results = []

    for rule_name, query in BUSINESS_RULES.items():

        violations = conn.execute(
            query
        ).fetchone()[0]

        results.append({
            "rule": rule_name,
            "violations": violations,
            "passed": violations == 0,
        })

    return results

def generate_quality_report():

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "table_profiles": [],
        "primary_key_checks": [],
        "foreign_key_checks": [],
        "business_rule_checks": [],
    }

    with get_connection() as conn:

        tables = conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'raw'
                AND table_type = 'BASE TABLE'
            ORDER BY table_name
            """
        ).fetchall()

        print("\nRunning data quality checks...")

        for (table_name,) in tables:

            print(f"Profiling: {table_name}")

            profile = profile_table(
                conn,
                table_name
            )

            report["table_profiles"].append(
                profile
            )

        report["primary_key_checks"] = (
            check_primary_keys(conn)
        )

        report["foreign_key_checks"] = (
            check_foreign_keys(conn)
        )

        report["business_rule_checks"] = (
            check_business_rules(conn)
        )

    all_checks = (
        report["primary_key_checks"]
        + report["foreign_key_checks"]
        + report["business_rule_checks"]
    )

    passed = sum(
        check["passed"] for check in all_checks
    )

    total = len(all_checks)

    report["summary"] = {
        "total_tables": len(
            report["table_profiles"]
        ),
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": total - passed,
        "pass_rate": round(
            passed / total * 100, 2
        ) if total else 0,
    }

    report_path = (
        REPORTS_DIR / "data_quality_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("DATA QUALITY SUMMARY")
    print("=" * 60)

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print("\nFAILED CHECKS:")

    for check in all_checks:

        if not check["passed"]:
            print(check)

    print(f"\nReport saved to: {report_path}")

    return report

if __name__ == "__main__":

    generate_quality_report()

