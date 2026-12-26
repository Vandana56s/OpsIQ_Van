# OpsIQ Root Cause Analysis Methodology

## Comparison Baseline

Business performance is compared against the
previous four occurrences of the same weekday.

This comparison helps account for weekly seasonality.

## GMV Decomposition

GMV is decomposed into delivered order volume
and average order value.

A symmetric decomposition allocates the GMV change
between volume and average order value effects.

The sum of both effects reconciles to the total
observed GMV change.

## Segment Analysis

GMV contributions are analyzed across product
categories, customer states and sellers.

Each segmentation dimension independently reconciles
to the total GMV change.

Contributions from different dimensions must not
be added together because they describe overlapping
views of the same business activity.

## Cancellation Rate Decomposition

Cancellation rate changes are decomposed into
regional rate effects and regional order mix effects.

Rate effects describe changes in cancellation
behavior within regions.

Mix effects describe changes in the distribution
of order volumes across regions.

## Calendar Event Context

Brazilian holidays and known calendar events,
including Black Friday, provide contextual information.

Calendar association does not establish causation.

## Root Cause Limitations

Measured contributors are not necessarily
underlying causal mechanisms.

Additional information such as marketing activity,
pricing changes, competitor behavior or website
traffic may be required to establish causation.
