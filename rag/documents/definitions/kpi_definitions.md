# OpsIQ Business KPI Definitions

## Gross Merchandise Value (GMV)

GMV represents the total merchandise value of delivered
orders in the OpsIQ analytical system.

GMV is calculated by summing item prices associated
with delivered orders.

Freight charges are excluded from merchandise GMV.

GMV is not equivalent to recognized company revenue,
profit or marketplace commission.

All monetary values are expressed in Brazilian Real (BRL).

## Average Order Value (AOV)

Average order value measures merchandise value per
eligible delivered order.

Formula:

AOV = Delivered GMV / Delivered orders with item records

Orders without valid item records are excluded from
the eligible denominator.

## Cancellation Rate

Cancellation rate measures the proportion of placed
orders that were cancelled.

Formula:

Cancellation Rate = Cancelled Orders / Total Orders \* 100

The Olist order status value "canceled" identifies
cancelled orders.

## Delivery Rate

Delivery rate measures the proportion of orders
that reached delivered status.

Formula:

Delivery Rate = Delivered Orders / Total Orders \* 100

## Late Delivery Rate

Late delivery rate measures the proportion of eligible
delivered orders that arrived after their estimated
delivery date.

Orders with missing delivery timestamps are excluded
from the eligible delivery records.

## Average Delivery Time

Average delivery time measures the elapsed time between
order purchase and customer delivery.

Delivery duration is measured in days.

Only valid delivery records are included.

## Percentage Change

Percentage Change = (Actual - Baseline) / Baseline \* 100

Percentage change is undefined when the baseline is zero.

## Percentage Point Change

Percentage point change measures the absolute difference
between two percentage rates.

For example, an increase from 2% to 5% represents
an increase of 3 percentage points.
