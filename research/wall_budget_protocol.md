# Matched training wall time on Fashion-MNIST development

The fixed-update comparisons select the grouped rational-quadratic fibre and spline coupling for a separate equal-time development study. Both see the same training/development split, four blocks, batch size, learning rate, optimizer, uniform dequantization and seeds. Every run restarts from the same model seed under a 65-second training budget. Synchronize and check the elapsed training time every ten updates. Report the resulting optimizer step count and any overshoot. The administrative cap is 2,500 updates. Development scoring, checkpoint serialization and model initialization occur outside the timed interval.

The same laptop GPU is used for both arms. No other GPU work is scheduled in the study interval. To limit order effects, reverse model order on alternating seeds. The official test archive remains outside the comparison. The top-level question is which family gives lower development BPD at comparable wall time. The previous 500-update results answer a separate question about equal update count. [Initial density protocol](gram_lift_protocol.md) · [Grouped fibre protocol](grouped_fibre_image_protocol.md)

## Results

All six rows completed. Spline coupling reached \(3.67058\pm0.01173\) BPD, compared with \(3.83155\pm0.00755\) for grouped RQS. The paired difference was \(0.16097\pm0.01434\) BPD. Deviations are sample standard deviations across seeds.

Coupling completed 1,430–1,690 updates in 65.27 seconds on average. Grouped RQS completed 440–500 updates in 66.22 seconds on average. Coupling's lead at this shape is larger under comparable training time than under equal updates. This is an exploratory comparison for the selected 49-token image geometry and reused development split. [Run-level data](../experiments/results/stage_d_wall_budget_v1/runs.jsonl) · [Summary](../experiments/results/stage_d_wall_budget_v1/summary.json)
