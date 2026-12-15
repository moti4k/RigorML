# Follow-up after inspecting the tape comparison

The earlier matched-time contrast suggests a freshness effect. This is exploratory re-use of the same contracts and outcomes. Preserve original decisions, receipts, fallback, price conventions, two half-days and the ten-second trade window. Use the same [Marketlens snapshot](https://doi.org/10.5281/zenodo.21933084), plus `deltas.parquet`.

At each base cutoff, start with the latest eligible full book. Apply only changes linked to its snapshot ID and market that arrived by cutoff and have exchange time at or before cutoff. Sort by exchange time, collection time and then stored order for ties. Each message replaces the size at one price, with zero deleting that price. If the original or updated book is invalid, keep the previous prediction for the whole comparison. Never repair quotes from later snapshots.

Report the original, updated and updated-plus-tape Brier scores. The last two use a common clock, with the same equal-weight blend as before. Report valid, crossed, empty and missing anchors, and the number of admitted updates. No inference across days and no selection of contracts. The archive documents occasional missing removals. Check for this by replaying the full linked chain to the next non-reseed snapshot separately after scoring. Never filter the forecast sample on this future check.
