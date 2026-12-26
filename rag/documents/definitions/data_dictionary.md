# OpsIQ Analytical Data Dictionary

## Data Source

OpsIQ uses the historical Brazilian Olist e-commerce
dataset covering transactions from 2016 to 2018.

The dataset does not represent current business activity.

## analytics.order_summary

Grain: One row per order.

Contains order identifiers, customer information,
order status, merchandise value, payment information,
review scores and delivery metrics.

This view is used for order-level business analysis.

## analytics.daily_demand

Grain: One row per calendar date.

Contains total orders, delivered orders,
cancelled orders and GMV.

The total_orders field is the demand forecasting target.

## analytics.monthly_kpis

Grain: One row per calendar month.

Contains monthly business KPIs, including GMV,
order counts, cancellation rate, delivery rate,
average order value and late delivery rate.

## analytics.category_performance

Grain: One row per product category.

Contains product category performance metrics,
including delivered merchandise GMV and order counts.

Category-level distinct order counts are not additive
because an order can contain multiple product categories.

## analytics.regional_performance

Grain: One row per customer state.

Contains regional order volumes, GMV, cancellation rates,
delivery metrics and review scores.

## analytics.seller_performance

Grain: One row per seller.

Contains seller order volumes, item counts, GMV
and associated order-level performance metrics.

Seller-level associations do not establish causation.

## analytics.customer_metrics

Grain: One row per unique customer.

Contains customer order frequency, lifetime GMV,
repeat purchase indicators and customer lifespan.

## Join Safety

Order items, payments and reviews can contain multiple
records per order.

These tables must be aggregated to the appropriate
grain before joining to prevent duplicated metrics.
