### Pilot (CIFAR-10 Dir 0.1, 1 seed, 12 h simulated, val-acc selection)

| method | trials | est. GPU-h |
|---|---:|---:|
| ca2fl | 9 | 4.1 |
| fadas | 18 | 8.1 |
| fedasync | 9 | 4.1 |
| fedavg | 3 | 1.0 |
| fedavgm | 6 | 1.9 |
| fedbuff | 3 | 1.4 |
| fedbuff_m | 12 | 5.4 |
| fedbuff_topk | 18 | 15.9 |
| fedprox | 9 | 2.9 |
| seafl | 9 | 4.1 |
| selfdistillcore | 6 | 2.7 |
| stalebank | 18 | 15.9 |
| **total** | **120** | **67.2** |

### Main + ablations (per seed)

| config | params (M) | upload/client (MB) | participations | server steps | est. GPU-h / seed |
|---|---:|---:|---:|---:|---:|
| main/bloodmnist_a0.3/ca2fl.yaml | 0.27 | 1.1 | 30855 | 3085 | 0.39 |
| main/bloodmnist_a0.3/fadas.yaml | 0.27 | 1.1 | 30855 | 3085 | 0.39 |
| main/bloodmnist_a0.3/fedasync.yaml | 0.27 | 1.1 | 30707 | 30707 | 0.39 |
| main/bloodmnist_a0.3/fedavg.yaml | 0.27 | 1.1 | 20760 | 1038 | 0.26 |
| main/bloodmnist_a0.3/fedavgm.yaml | 0.27 | 1.1 | 20760 | 1038 | 0.26 |
| main/bloodmnist_a0.3/fedbuff.yaml | 0.27 | 1.1 | 30855 | 3085 | 0.39 |
| main/bloodmnist_a0.3/fedbuff_m.yaml | 0.27 | 1.1 | 30855 | 3085 | 0.39 |
| main/bloodmnist_a0.3/fedbuff_topk.yaml | 0.27 | 0.4 | 45299 | 4529 | 0.56 |
| main/bloodmnist_a0.3/fedprox.yaml | 0.27 | 1.1 | 20760 | 1038 | 0.26 |
| main/bloodmnist_a0.3/seafl.yaml | 0.27 | 1.1 | 30855 | 3085 | 0.39 |
| main/bloodmnist_a0.3/selfdistillcore.yaml | 0.27 | 0.7 | 25620 | 1281 | 0.32 |
| main/bloodmnist_a0.3/stalebank.yaml | 0.27 | 0.4 | 45299 | 4529 | 0.56 |
| main/cifar100_a0.3/ca2fl.yaml | 11.22 | 44.9 | 14476 | 1447 | 0.91 |
| main/cifar100_a0.3/fadas.yaml | 11.22 | 44.9 | 14476 | 1447 | 0.91 |
| main/cifar100_a0.3/fedasync.yaml | 11.22 | 44.9 | 14403 | 14403 | 0.91 |
| main/cifar100_a0.3/fedavg.yaml | 11.22 | 44.9 | 10820 | 541 | 0.70 |
| main/cifar100_a0.3/fedavgm.yaml | 11.22 | 44.9 | 10820 | 541 | 0.70 |
| main/cifar100_a0.3/fedbuff.yaml | 11.22 | 44.9 | 14476 | 1447 | 0.91 |
| main/cifar100_a0.3/fedbuff_m.yaml | 11.22 | 44.9 | 14476 | 1447 | 0.91 |
| main/cifar100_a0.3/fedbuff_topk.yaml | 11.22 | 18.0 | 27907 | 2790 | 1.68 |
| main/cifar100_a0.3/fedprox.yaml | 11.22 | 44.9 | 10820 | 541 | 0.70 |
| main/cifar100_a0.3/seafl.yaml | 11.22 | 44.9 | 14476 | 1447 | 0.91 |
| main/cifar100_a0.3/selfdistillcore.yaml | 11.22 | 26.9 | 16040 | 802 | 0.99 |
| main/cifar100_a0.3/stalebank.yaml | 11.22 | 18.0 | 27907 | 2790 | 1.68 |
| main/cifar10_a0.1/ca2fl.yaml | 11.17 | 44.7 | 14436 | 1443 | 0.90 |
| main/cifar10_a0.1/fadas.yaml | 11.17 | 44.7 | 14436 | 1443 | 0.90 |
| main/cifar10_a0.1/fedasync.yaml | 11.17 | 44.7 | 14444 | 14444 | 0.91 |
| main/cifar10_a0.1/fedavg.yaml | 11.17 | 44.7 | 10460 | 523 | 0.64 |
| main/cifar10_a0.1/fedavgm.yaml | 11.17 | 44.7 | 10460 | 523 | 0.64 |
| main/cifar10_a0.1/fedbuff.yaml | 11.17 | 44.7 | 14436 | 1443 | 0.90 |
| main/cifar10_a0.1/fedbuff_m.yaml | 11.17 | 44.7 | 14436 | 1443 | 0.90 |
| main/cifar10_a0.1/fedbuff_topk.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| main/cifar10_a0.1/fedprox.yaml | 11.17 | 44.7 | 10460 | 523 | 0.64 |
| main/cifar10_a0.1/seafl.yaml | 11.17 | 44.7 | 14436 | 1443 | 0.90 |
| main/cifar10_a0.1/selfdistillcore.yaml | 11.17 | 26.8 | 15060 | 753 | 0.90 |
| main/cifar10_a0.1/stalebank.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| main/cifar10_a0.5/ca2fl.yaml | 11.17 | 44.7 | 14446 | 1444 | 0.91 |
| main/cifar10_a0.5/fadas.yaml | 11.17 | 44.7 | 14446 | 1444 | 0.91 |
| main/cifar10_a0.5/fedasync.yaml | 11.17 | 44.7 | 14438 | 14438 | 0.91 |
| main/cifar10_a0.5/fedavg.yaml | 11.17 | 44.7 | 10640 | 532 | 0.68 |
| main/cifar10_a0.5/fedavgm.yaml | 11.17 | 44.7 | 10640 | 532 | 0.68 |
| main/cifar10_a0.5/fedbuff.yaml | 11.17 | 44.7 | 14446 | 1444 | 0.91 |
| main/cifar10_a0.5/fedbuff_m.yaml | 11.17 | 44.7 | 14446 | 1444 | 0.91 |
| main/cifar10_a0.5/fedbuff_topk.yaml | 11.17 | 17.9 | 28232 | 2823 | 1.70 |
| main/cifar10_a0.5/fedprox.yaml | 11.17 | 44.7 | 10640 | 532 | 0.68 |
| main/cifar10_a0.5/seafl.yaml | 11.17 | 44.7 | 14446 | 1444 | 0.91 |
| main/cifar10_a0.5/selfdistillcore.yaml | 11.17 | 26.8 | 15520 | 776 | 0.96 |
| main/cifar10_a0.5/stalebank.yaml | 11.17 | 17.9 | 28232 | 2823 | 1.70 |
| main/femnist/ca2fl.yaml | 6.60 | 26.4 | 11734 | 1173 | 0.13 |
| main/femnist/fadas.yaml | 6.60 | 26.4 | 11734 | 1173 | 0.13 |
| main/femnist/fedasync.yaml | 6.60 | 26.4 | 11856 | 11856 | 0.13 |
| main/femnist/fedavg.yaml | 6.60 | 26.4 | 9560 | 478 | 0.11 |
| main/femnist/fedavgm.yaml | 6.60 | 26.4 | 9560 | 478 | 0.11 |
| main/femnist/fedbuff.yaml | 6.60 | 26.4 | 11734 | 1173 | 0.13 |
| main/femnist/fedbuff_m.yaml | 6.60 | 26.4 | 11734 | 1173 | 0.13 |
| main/femnist/fedbuff_topk.yaml | 6.60 | 10.6 | 25905 | 2590 | 0.24 |
| main/femnist/fedprox.yaml | 6.60 | 26.4 | 9560 | 478 | 0.11 |
| main/femnist/seafl.yaml | 6.60 | 26.4 | 11734 | 1173 | 0.13 |
| main/femnist/selfdistillcore.yaml | 6.60 | 15.8 | 15280 | 764 | 0.15 |
| main/femnist/stalebank.yaml | 6.60 | 10.6 | 25905 | 2590 | 0.24 |
| ablation/EF_on.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/K_10.yaml | 11.17 | 8.9 | 42999 | 4299 | 2.46 |
| ablation/K_100.yaml | 11.17 | 44.7 | 14436 | 1443 | 0.90 |
| ablation/K_35.yaml | 11.17 | 31.3 | 19214 | 1921 | 1.17 |
| ablation/K_5.yaml | 11.17 | 4.5 | 57635 | 5763 | 3.21 |
| ablation/K_50.yaml | 11.17 | 44.7 | 14436 | 1443 | 0.90 |
| ablation/M_20.yaml | 11.17 | 17.9 | 28499 | 1424 | 1.68 |
| ablation/M_5.yaml | 11.17 | 17.9 | 28513 | 5702 | 1.68 |
| ablation/lambda_0.0.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/lambda_0.5.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/lambda_0.8.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/lambda_0.9.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/norm_bn.yaml | 11.17 | 17.9 | 28470 | 2847 | 2.17 |
| ablation/quality_current.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/quality_off.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/retention_coupled.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/special_eq_fedbuff.yaml | 11.17 | 44.7 | 14436 | 1443 | 0.90 |
| ablation/staleness_exp.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/staleness_none.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |
| ablation/staleness_poly1.yaml | 11.17 | 17.9 | 28470 | 2847 | 1.67 |

Total for one seed: 75.0 GPU-h (main 41.6, ablations 33.5); x3 seeds = 225.1 GPU-h; + pilot 67.2 GPU-h
