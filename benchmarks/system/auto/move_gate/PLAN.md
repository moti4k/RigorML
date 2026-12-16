# Is a five-second move easier to forecast in parts?

Record before fitting additional rules. This is a new controlled test on the [previously seen ETHUSDT sample](../PROTOCOL.md). Its first six rules and abstention remain the controls. The historical archive has already been scored. No fresh holdout or executable return claim.

Take a cue from [supervising changes during training](../retrospective/README.md#a-separate-implementation-worth-testing). Distinguish the event of a nonzero endpoint change from its conditional size. A change followed by a reversal can have a zero endpoint change. We do not observe next-event hazard in this experiment.

- Add a hurdle model for P(Y != 0 | X) times E(Y | X,Y != 0), where Y is the signed midpoint movement over five seconds following 250 ms delay. Zero is observed flat movement. Do not assign zero to missing labels.
- Fit a constant gate instead, retaining the conditional regressor. Also fit E(max(Y,0)|X) minus E(max(-Y,0)|X) using two regressors on all rows, and a single 128-step tree booster. Keep the 64-step tree control. Compare training support and charge all fitting. Equal iteration counts need not mean equal runtime.
- One quality run with all eligible histories and one CPU. Choose using the standard two earlier files only. Act only above the historical spread plus fees. Freeze before the four audit files. Keep fee and latency stress results and report unresolved actions. Verify the frozen actions from training again.
- Primary diagnostic for this change requires the hurdle to outperform the constant gate and both iteration controls on equal-file mean net basis points per matched opportunity, and to beat abstention on at least three audit files. Keep the pre-audit selection even on failure. No promotion without confirmation in a new setting.
- Cost limit 300 s for search, 300 s for checking. Separately log input preparation, retrieval and testing. One reused dataset, no trade API. A user-specified Python rule can be tested independently with the same clocks.
