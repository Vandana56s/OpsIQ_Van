# OpsIQ Data Quality and Reliability

## Data Architecture

The system uses three logical data layers.

The raw layer preserves source records.

The clean layer standardizes and validates records.

The analytics layer provides business-ready views.

## Data Quality Checks

Checks include missing values, duplicate records,
invalid identifiers, inconsistent relationships,
invalid dates and unexpected metric values.

## Missing Delivery Dates

The historical dataset contains eight orders marked
as delivered without customer delivery timestamps.

These records remain relevant to order counts
but are excluded from delivery duration calculations.

## Geolocation Cleaning

Multiple geolocation records can exist for a
single postal code.

The clean layer aggregates location observations
using representative median coordinates.

## Analytical Reconciliation

Aggregated business metrics are reconciled against
their underlying source records.

Segment-level GMV contributions should reconcile
to the total observed GMV change.

## Missing Information

The system must distinguish missing data from
a confirmed value of zero.

Unsupported business questions should receive
an insufficient-information response.

## Historical Scope

The Olist dataset is historical.

The application cannot establish present-day business
conditions without additional current data sources.
