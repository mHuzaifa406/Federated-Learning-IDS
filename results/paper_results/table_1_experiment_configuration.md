| Experimental setting | Value |
| --- | --- |
| Dataset | CIC-IDS-2017 |
| Prediction task | Binary: Benign vs Attack |
| Input features | 78 |
| Model | MLP: 78 input features, 2 output classes |
| Clients | 10 |
| Federated rounds | 10 |
| Partition | Dirichlet non-IID, alpha=0.5, seed=43 |
| Local epochs | 2 |
| Learning rate | 0.015 |
| Batch size | 512 |
| Calibration seeds | 54, 55, 56 |
| Calibration quantile | 0.975 |
| Calibrated Z threshold | 4.952223 |
| Persistence | 2 consecutive alert rounds |
| Attack scenarios | 20% label-flipping; client 7 and client 5; onset round 4 |
| Independent binary test split | 565,573 records; Benign 454,264; Attack 111,309 |
