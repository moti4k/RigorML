# Can a constant lag reconstruct the visible state?

Logged before running the follow-up on the eight previously opened [files](../files.sha256). This is a retrospective measurement. Use no new labels, actions, cost assumptions or model tuning.

For each instrument separately, fix two delays from the first file (1 May 2026) using the nearest rank median and 99th percentile of collector minus event time over all rows. Also compare zero delay. Reject negative measured gaps or unordered event or receipt clocks on this panel. Test on 1 June, 1 July and 1 August only. Use immutable input sequence to break ties within an exchange timestamp. There is no separate publication clock here.

For each later file use the 8,640 exact ten-second marks starting at UTC midnight. There is no warm start from another date. Require both event and collector clocks strictly before the mark, and age at most 300 ms from the event for a usable full snapshot. Compare with the same rule after replacing receipt by event plus the fixed delay. No interpolation. Keep missed or unusable marks in totals.

Report counts of identical rows, both absent, false availability, missed availability and different rows when both visible. Additionally count proxy rows received at or after the decision (includes false availability) and changed bid or ask prices when both present. Compare every selected row to a second calculation via binary search on both monotone clocks. Use both per-file and pooled counts. A single premature selection refutes exact equivalence on this panel. No percentage constitutes a deployment threshold. Collector receipt is only a proxy for a particular view of that feed. Multi-source corrections and release times require separate fixtures.
