**Table R1.** Protocol and feature set, random forest

| Feature set | Protocol | Test pairs per fold | Balanced accuracy | MCC | ROC-AUC | EF at top 10% | EF ceiling |
|---|---|---|---|---|---|---|---|
| Pair descriptors only | Random over pairs | 1551 | 0.784 ± 0.011 | 0.680 ± 0.014 | 0.928 | 1.152 | 1.155 |
| Pair descriptors only | Anchor held out | 1551 | 0.678 ± 0.054 | 0.500 ± 0.090 | 0.864 | 1.165 | 1.174 |
| Pair descriptors only | One component unseen | 2480 | 0.704 ± 0.031 | 0.558 ± 0.051 | 0.887 | 1.154 | 1.156 |
| Pair descriptors only | Both components unseen | 311 | 0.609 ± 0.055 | 0.357 ± 0.095 | 0.805 | 1.142 | 1.142 |
| Molecular descriptors only | Random over pairs | 1551 | 0.863 ± 0.007 | 0.798 ± 0.017 | 0.966 | 1.155 | 1.155 |
| Molecular descriptors only | Anchor held out | 1551 | 0.749 ± 0.053 | 0.643 ± 0.061 | 0.923 | 1.164 | 1.174 |
| Molecular descriptors only | One component unseen | 2480 | 0.777 ± 0.025 | 0.679 ± 0.036 | 0.934 | 1.153 | 1.156 |
| Molecular descriptors only | Both components unseen | 311 | 0.666 ± 0.024 | 0.504 ± 0.040 | 0.846 | 1.142 | 1.142 |
| Pair + molecular | Random over pairs | 1551 | 0.849 ± 0.011 | 0.782 ± 0.020 | 0.963 | 1.152 | 1.155 |
| Pair + molecular | Anchor held out | 1551 | 0.735 ± 0.055 | 0.619 ± 0.073 | 0.918 | 1.171 | 1.174 |
| Pair + molecular | One component unseen | 2480 | 0.766 ± 0.025 | 0.663 ± 0.035 | 0.929 | 1.150 | 1.156 |
| Pair + molecular | Both components unseen | 311 | 0.666 ± 0.015 | 0.500 ± 0.018 | 0.843 | 1.122 | 1.142 |
| Pair + molecular + fingerprints | Random over pairs | 1551 | 0.867 ± 0.017 | 0.814 ± 0.024 | 0.979 | 1.154 | 1.155 |
| Pair + molecular + fingerprints | Anchor held out | 1551 | 0.751 ± 0.037 | 0.650 ± 0.043 | 0.956 | 1.172 | 1.174 |
| Pair + molecular + fingerprints | One component unseen | 2480 | 0.775 ± 0.027 | 0.687 ± 0.035 | 0.962 | 1.155 | 1.156 |
| Pair + molecular + fingerprints | Both components unseen | 311 | 0.640 ± 0.055 | 0.481 ± 0.094 | 0.897 | 1.137 | 1.142 |


**Table R2.** Tuned model families

| Model | Protocol | Balanced accuracy | MCC | ROC-AUC | EF at top 10% | EF ceiling |
|---|---|---|---|---|---|---|
| Logistic regression | Random over pairs | 0.621 ± 0.011 | 0.373 | 0.842 | 1.149 | 1.155 |
| Logistic regression | Anchor held out | 0.611 ± 0.026 | 0.333 | 0.808 | 1.110 | 1.174 |
| Logistic regression | One component unseen | 0.602 ± 0.012 | 0.331 | 0.829 | 1.150 | 1.156 |
| Logistic regression | Both components unseen | 0.603 ± 0.045 | 0.335 | 0.789 | 1.121 | 1.142 |
| Random forest | Random over pairs | 0.849 ± 0.011 | 0.782 | 0.963 | 1.152 | 1.155 |
| Random forest | Anchor held out | 0.735 ± 0.055 | 0.619 | 0.918 | 1.171 | 1.174 |
| Random forest | One component unseen | 0.766 ± 0.025 | 0.663 | 0.929 | 1.150 | 1.156 |
| Random forest | Both components unseen | 0.666 ± 0.015 | 0.500 | 0.843 | 1.122 | 1.142 |
| Extremely randomised trees | Random over pairs | 0.861 ± 0.010 | 0.795 | 0.957 | 1.126 | 1.155 |
| Extremely randomised trees | Anchor held out | 0.738 ± 0.057 | 0.621 | 0.914 | 1.154 | 1.174 |
| Extremely randomised trees | One component unseen | 0.776 ± 0.040 | 0.674 | 0.929 | 1.130 | 1.156 |
| Extremely randomised trees | Both components unseen | 0.686 ± 0.034 | 0.530 | 0.856 | 1.133 | 1.142 |
| Histogram gradient boosting | Random over pairs | 0.876 ± 0.012 | 0.806 | 0.971 | 1.155 | 1.155 |
| Histogram gradient boosting | Anchor held out | 0.777 ± 0.048 | 0.661 | 0.924 | 1.160 | 1.174 |
| Histogram gradient boosting | One component unseen | 0.800 ± 0.020 | 0.698 | 0.939 | 1.155 | 1.156 |
| Histogram gradient boosting | Both components unseen | 0.711 ± 0.029 | 0.547 | 0.861 | 1.137 | 1.142 |
| Gaussian naive Bayes | Random over pairs | 0.678 ± 0.016 | 0.243 | 0.761 | 1.145 | 1.155 |
| Gaussian naive Bayes | Anchor held out | 0.662 ± 0.023 | 0.221 | 0.738 | 1.163 | 1.174 |
| Gaussian naive Bayes | One component unseen | 0.669 ± 0.006 | 0.232 | 0.753 | 1.142 | 1.156 |
| Gaussian naive Bayes | Both components unseen | 0.668 ± 0.041 | 0.223 | 0.752 | 1.133 | 1.142 |


**Table R3.** Penalty for a stricter protocol, over repeated partitions

| Metric | Strict protocol | Penalty against a random split | Repeats |
|---|---|---|---|
| Balanced accuracy | Anchor held out | 0.111 (95% CI 0.084 to 0.140) | 20 |
| Balanced accuracy | Both components unseen | 0.192 (95% CI 0.172 to 0.215) | 20 |
| MCC | Anchor held out | 0.162 (95% CI 0.127 to 0.200) | 20 |
| MCC | Both components unseen | 0.308 (95% CI 0.268 to 0.358) | 20 |


**Table R4.** Two further public data sets

| Data set | Pairs | Base rate | Pairs with neither component in training | Balanced accuracy | MCC | ROC-AUC | EF at top 10% | EF ceiling at top 10% |
|---|---|---|---|---|---|---|---|---|
| Energetic co-crystals | 894 | 0.132 | 301 | 0.501 | 0.006 | 0.742 | 3.66 | 7.58 |
| Energetic co-crystals, pairs sharing no component with training | 301 | 0.050 | 301 | 0.502 | 0.013 | 0.595 | 2.68 | 10.00 |


**Table R5.** Class counts per fold, every protocol

| Protocol | Fold | Train pairs | Train + | Train - | Test pairs | Test + | Test - | Test base rate | Test pairs with a component seen in training |
|---|---|---|---|---|---|---|---|---|---|
| Random over pairs | 1 | 6205 | 5371 | 834 | 1552 | 1343 | 209 | 0.865 | 1462 |
| Random over pairs | 2 | 6205 | 5371 | 834 | 1552 | 1343 | 209 | 0.865 | 1469 |
| Random over pairs | 3 | 6206 | 5372 | 834 | 1551 | 1342 | 209 | 0.865 | 1474 |
| Random over pairs | 4 | 6206 | 5371 | 835 | 1551 | 1343 | 208 | 0.866 | 1481 |
| Random over pairs | 5 | 6206 | 5371 | 835 | 1551 | 1343 | 208 | 0.866 | 1482 |
| Anchor held out | 1 | 6482 | 5663 | 819 | 1275 | 1051 | 224 | 0.824 | 1146 |
| Anchor held out | 2 | 6214 | 5325 | 889 | 1543 | 1389 | 154 | 0.900 | 1413 |
| Anchor held out | 3 | 5708 | 4862 | 846 | 2049 | 1852 | 197 | 0.904 | 1693 |
| Anchor held out | 4 | 5994 | 5152 | 842 | 1763 | 1562 | 201 | 0.886 | 1647 |
| Anchor held out | 5 | 6630 | 5854 | 776 | 1127 | 860 | 267 | 0.763 | 1001 |
| One component unseen | 1 | 5225 | 4486 | 739 | 2276 | 1999 | 277 | 0.878 | 1856 |
| One component unseen | 2 | 4683 | 4094 | 589 | 2684 | 2285 | 399 | 0.851 | 2099 |
| One component unseen | 3 | 5321 | 4583 | 738 | 2215 | 1934 | 281 | 0.873 | 1750 |
| One component unseen | 4 | 4442 | 3875 | 567 | 2877 | 2468 | 409 | 0.858 | 2302 |
| One component unseen | 5 | 5156 | 4459 | 697 | 2350 | 2032 | 318 | 0.865 | 1992 |
| Both components unseen | 1 | 5225 | 4486 | 739 | 256 | 229 | 27 | 0.895 | 0 |
| Both components unseen | 2 | 4683 | 4094 | 589 | 390 | 335 | 55 | 0.859 | 0 |
| Both components unseen | 3 | 5321 | 4583 | 738 | 221 | 197 | 24 | 0.891 | 0 |
| Both components unseen | 4 | 4442 | 3875 | 567 | 438 | 371 | 67 | 0.847 | 0 |
| Both components unseen | 5 | 5156 | 4459 | 697 | 251 | 223 | 28 | 0.888 | 0 |
| Size band held out | 1 | 5890 | 5354 | 536 | 1867 | 1360 | 507 | 0.728 | 1782 |
| Size band held out | 2 | 6521 | 5727 | 794 | 1236 | 987 | 249 | 0.799 | 1204 |
| Size band held out | 3 | 5882 | 4997 | 885 | 1875 | 1717 | 158 | 0.916 | 1792 |
| Size band held out | 4 | 6369 | 5430 | 939 | 1388 | 1284 | 104 | 0.925 | 1292 |
| Size band held out | 5 | 6366 | 5348 | 1018 | 1391 | 1366 | 25 | 0.982 | 985 |


**Table R6.** Permutation importance over every fold

| Protocol | Feature | Block | Mean importance | Mean rank | Best rank | Worst rank |
|---|---|---|---|---|---|---|
| Anchor held out | c_mw | structural | +0.0583 ± 0.0186 | 1.0 | 1 | 1 |
| Anchor held out | d_mw | structural | +0.0195 ± 0.0101 | 3.4 | 2 | 7 |
| Anchor held out | c_molar_refractivity | structural | +0.0173 ± 0.0055 | 2.8 | 2 | 4 |
| Anchor held out | c_heavy_atoms | structural | +0.0149 ± 0.0068 | 5.0 | 3 | 9 |
| Anchor held out | c_logp | structural | +0.0107 ± 0.0029 | 5.8 | 4 | 8 |
| Anchor held out | c_rotb | structural | +0.0097 ± 0.0041 | 7.6 | 3 | 12 |
| Anchor held out | d_hbd | structural | +0.0096 ± 0.0057 | 7.4 | 4 | 11 |
| Anchor held out | logp_sum | physics | +0.0070 ± 0.0063 | 11.6 | 5 | 32 |
| Anchor held out | c_tpsa | structural | +0.0068 ± 0.0023 | 10.6 | 7 | 20 |
| Anchor held out | c_frac_csp3 | structural | +0.0061 ± 0.0017 | 10.2 | 9 | 12 |
| Anchor held out | tpsa_gap | physics | +0.0050 ± 0.0071 | 14.2 | 6 | 29 |
| Anchor held out | c_arom_rings | structural | +0.0042 ± 0.0021 | 13.6 | 11 | 16 |
| Both components unseen | c_mw | structural | +0.0504 ± 0.0305 | 5.2 | 1 | 22 |
| Both components unseen | d_mw | structural | +0.0270 ± 0.0294 | 7.0 | 1 | 25 |
| Both components unseen | d_hbd | structural | +0.0156 ± 0.0113 | 7.8 | 2 | 19 |
| Both components unseen | d_tpsa | structural | +0.0113 ± 0.0181 | 10.4 | 3 | 28 |
| Both components unseen | d_frac_csp3 | structural | +0.0071 ± 0.0108 | 14.6 | 4 | 25 |
| Both components unseen | c_heavy_atoms | structural | +0.0066 ± 0.0204 | 12.4 | 2 | 33 |
| Both components unseen | c_rotb | structural | +0.0057 ± 0.0058 | 14.2 | 8 | 30 |
| Both components unseen | logp_sum | physics | +0.0056 ± 0.0095 | 15.2 | 5 | 32 |
| Both components unseen | c_logp | structural | +0.0046 ± 0.0049 | 15.2 | 7 | 29 |
| Both components unseen | c_molar_refractivity | structural | +0.0044 ± 0.0164 | 15.2 | 3 | 31 |
| Both components unseen | c_tpsa | structural | +0.0044 ± 0.0097 | 12.6 | 6 | 28 |
| Both components unseen | d_molar_refractivity | structural | +0.0041 ± 0.0268 | 20.0 | 2 | 33 |


**Table R7.** Calibration under the component-disjoint protocol

| Predicted probability bin | Pairs | Mean predicted | Observed positive rate |
|---|---|---|---|
| 0.0-0.1 | 2 | 0.096 | 0.000 |
| 0.1-0.2 | 12 | 0.156 | 0.167 |
| 0.2-0.3 | 18 | 0.251 | 0.167 |
| 0.3-0.4 | 22 | 0.343 | 0.045 |
| 0.4-0.5 | 29 | 0.457 | 0.276 |
| 0.5-0.6 | 42 | 0.552 | 0.381 |
| 0.6-0.7 | 47 | 0.653 | 0.617 |
| 0.7-0.8 | 118 | 0.759 | 0.814 |
| 0.8-0.9 | 301 | 0.855 | 0.890 |
| 0.9-1.0 | 965 | 0.963 | 0.966 |


**Table R8.** Metrics against the decision threshold, component-disjoint protocol

| Threshold | Balanced accuracy | MCC | Precision | Recall | Share called positive |
|---|---|---|---|---|---|
| 0.30 | 0.565 | 0.309 | 0.886 | 0.996 | 0.979 |
| 0.40 | 0.617 | 0.429 | 0.898 | 0.996 | 0.965 |
| 0.50 | 0.666 | 0.497 | 0.910 | 0.990 | 0.947 |
| 0.60 | 0.725 | 0.556 | 0.926 | 0.978 | 0.920 |
| 0.65 | 0.747 | 0.571 | 0.932 | 0.971 | 0.907 |
| 0.70 | 0.759 | 0.555 | 0.936 | 0.956 | 0.889 |
| 0.80 | 0.779 | 0.480 | 0.948 | 0.886 | 0.814 |
| 0.90 | 0.762 | 0.362 | 0.966 | 0.688 | 0.620 |


**Table R9.** Most strongly correlated feature pairs

| Feature | Feature  | Spearman rho |
|---|---|---|
| c_heavy_atoms | c_molar_refractivity | 0.950 |
| d_heavy_atoms | d_molar_refractivity | 0.933 |
| hb_pair_dD_cA | d_hbd | 0.925 |
| c_mw | c_molar_refractivity | 0.916 |
| c_mw | c_heavy_atoms | 0.911 |
| hb_pair_cD_dA | c_hbd | 0.910 |
| d_mw | d_heavy_atoms | 0.898 |
| d_mw | d_molar_refractivity | 0.894 |
| mw_ratio | heavy_atom_ratio | 0.865 |
| logp_sum | c_logp | 0.780 |


**Table R10.** Hyperparameters selected inside the training part of each evaluation

| Model family | Selected setting |
|---|---|
| Logistic regression | C = 10.0 |
| Random forest | n_estimators = 600; max_features = sqrt; min_samples_leaf = 1 |
| Extremely randomised trees | n_estimators = 600; max_features = 0.3 |
| Histogram gradient boosting | learning_rate = 0.1; max_leaf_nodes = 63; l2_regularization = 1.0 |
| Gaussian naive Bayes | no tunable hyperparameter |


**Table R11.** Feature columns carrying no information

| Feature column | Kind |
|---|---|
| abs_delta_pka | delta-pKa term |
| d_fp6 | fingerprint bit |
| delta_pka | delta-pKa term |
| delta_pka_grey_zone | delta-pKa term |
| delta_pka_known | delta-pKa term |


**Table R12.** Effect of the evaluation set's base rate on each metric, with the model and its predictions held fixed

| Base rate | n | Balanced acc. | ROC-AUC | MCC | Precision | Brier | EF 10% | EF ceiling 10% |
|---|---|---|---|---|---|---|---|---|
| 0.050 | 211 | 0.666 | 0.867 | 0.157 | 0.076 | 0.425 | 5.22 | 10.00 |
| 0.100 | 223 | 0.668 | 0.861 | 0.216 | 0.142 | 0.405 | 4.58 | 10.00 |
| 0.157 | 238 | 0.666 | 0.860 | 0.265 | 0.217 | 0.381 | 3.94 | 6.43 |
| 0.300 | 287 | 0.666 | 0.863 | 0.355 | 0.392 | 0.319 | 2.83 | 3.34 |
| 0.500 | 402 | 0.666 | 0.861 | 0.436 | 0.601 | 0.234 | 1.90 | 2.00 |
| 0.648 | 571 | 0.666 | 0.861 | 0.476 | 0.735 | 0.170 | 1.49 | 1.54 |
| 0.800 | 1005 | 0.666 | 0.861 | 0.500 | 0.858 | 0.105 | 1.24 | 1.25 |
| 0.866 | 1500 | 0.666 | 0.861 | 0.498 | 0.907 | 0.077 | 1.15 | 1.15 |


**Table R13.** Molecule-level size-held-out protocol, by band. Both components of every test pair fall inside the band

| Band | Heavy atoms held out | Test pairs | Training pairs | Test base rate | Balanced acc. | MCC | ROC-AUC |
|---|---|---|---|---|---|---|---|
| 1 | 1-10 | 1000 | 3299 | 0.689 | 0.575 | 0.252 | 0.675 |
| 2 | 11-13 | 429 | 4732 | 0.737 | 0.609 | 0.376 | 0.689 |
| 3 | 14-18 | 474 | 4881 | 0.943 | 0.500 | 0.000 | 0.853 |
| 4 | 19-24 | 136 | 6249 | 0.985 | 0.500 | 0.000 | 0.474 |
| 5 | 25-54 | 109 | 6258 | 0.991 | 0.500 | 0.000 | 0.264 |


**Table R14.** Component-disjoint folds against random splits subsampled to the same training size

| Fold | Training pairs | Test pairs | Component-disjoint bal. acc. | Size-matched random bal. acc. | Component-disjoint MCC | Size-matched random MCC |
|---|---|---|---|---|---|---|
| 1 | 5225 | 256 | 0.664 | 0.852 | 0.522 | 0.795 |
| 2 | 4683 | 390 | 0.659 | 0.819 | 0.491 | 0.743 |
| 3 | 5321 | 221 | 0.643 | 0.841 | 0.477 | 0.763 |
| 4 | 4442 | 438 | 0.671 | 0.836 | 0.487 | 0.763 |
| 5 | 5156 | 251 | 0.690 | 0.844 | 0.520 | 0.758 |


**Table R15.** The four protocols under a representation that assigns the two components to roles and under one that does not

| Representation | Features | Protocol | Balanced acc. | MCC |
|---|---|---|---|---|
| Anchor and partner roles | 33 | Random over pairs | 0.849 | 0.782 |
| Anchor and partner roles | 33 | Anchor held out | 0.735 | 0.619 |
| Anchor and partner roles | 33 | One component unseen | 0.766 | 0.663 |
| Anchor and partner roles | 33 | Both components unseen | 0.666 | 0.500 |
| Order-invariant (sum and absolute difference) | 40 | Random over pairs | 0.854 | 0.786 |
| Order-invariant (sum and absolute difference) | 40 | Anchor held out | 0.800 | 0.712 |
| Order-invariant (sum and absolute difference) | 40 | One component unseen | 0.758 | 0.648 |
| Order-invariant (sum and absolute difference) | 40 | Both components unseen | 0.650 | 0.462 |


**Table R16.** Penalty for a stricter protocol, paired within each partition, with empirical repartition intervals over 50 partitions

| Metric | Stricter protocol | Partitions | Paired penalty | SD | Repartition interval |
|---|---|---|---|---|---|
| Balanced accuracy | Anchor held out | 50 | 0.110 | 0.014 | 0.081 to 0.128 |
| MCC | Anchor held out | 50 | 0.162 | 0.021 | 0.118 to 0.201 |
| Balanced accuracy | Both components unseen | 50 | 0.192 | 0.015 | 0.162 to 0.219 |
| MCC | Both components unseen | 50 | 0.313 | 0.031 | 0.259 to 0.383 |


**Table R17.** Effect of adding a feature block, computed paired fold by fold on identical splits

| Protocol | Metric | From | To | Folds | Paired difference | SD | Fold range | Folds improved |
|---|---|---|---|---|---|---|---|---|
| Random over pairs | Balanced accuracy | Molecular descriptors only | Pair + molecular | 5 | -0.014 | 0.006 | -0.024 to -0.009 | 0 |
| Random over pairs | MCC | Molecular descriptors only | Pair + molecular | 5 | -0.016 | 0.008 | -0.029 to -0.010 | 0 |
| Random over pairs | Balanced accuracy | Pair + molecular | Pair + molecular + fingerprints | 5 | 0.018 | 0.012 | 0.004 to 0.032 | 5 |
| Random over pairs | MCC | Pair + molecular | Pair + molecular + fingerprints | 5 | 0.032 | 0.013 | 0.012 to 0.044 | 5 |
| Both components unseen | Balanced accuracy | Molecular descriptors only | Pair + molecular | 5 | -0.001 | 0.021 | -0.025 to 0.021 | 2 |
| Both components unseen | MCC | Molecular descriptors only | Pair + molecular | 5 | -0.004 | 0.044 | -0.063 to 0.042 | 2 |
| Both components unseen | Balanced accuracy | Pair + molecular | Pair + molecular + fingerprints | 5 | -0.025 | 0.046 | -0.081 to 0.038 | 2 |
| Both components unseen | MCC | Pair + molecular | Pair + molecular + fingerprints | 5 | -0.018 | 0.086 | -0.141 to 0.084 | 2 |


**Table R18.** Model families with hyperparameters selected inside each outer training fold

| Model family | Protocol | Balanced acc. | MCC | ROC-AUC |
|---|---|---|---|---|
| Logistic regression | Random over pairs | 0.622 | 0.376 | 0.841 |
| Logistic regression | Anchor held out | 0.594 | 0.310 | 0.809 |
| Logistic regression | One component unseen | 0.602 | 0.335 | 0.829 |
| Logistic regression | Both components unseen | 0.590 | 0.319 | 0.788 |
| Gaussian naive Bayes | Random over pairs | 0.678 | 0.243 | 0.761 |
| Gaussian naive Bayes | Anchor held out | 0.662 | 0.221 | 0.738 |
| Gaussian naive Bayes | One component unseen | 0.669 | 0.232 | 0.753 |
| Gaussian naive Bayes | Both components unseen | 0.668 | 0.223 | 0.752 |
| Random forest | Random over pairs | 0.849 | 0.781 | 0.963 |
| Random forest | Anchor held out | 0.736 | 0.621 | 0.917 |
| Random forest | One component unseen | 0.768 | 0.666 | 0.929 |
| Random forest | Both components unseen | 0.664 | 0.503 | 0.843 |
| Extremely randomised trees | Random over pairs | 0.859 | 0.792 | 0.957 |
| Extremely randomised trees | Anchor held out | 0.734 | 0.616 | 0.916 |
| Extremely randomised trees | One component unseen | 0.776 | 0.673 | 0.929 |
| Extremely randomised trees | Both components unseen | 0.688 | 0.537 | 0.856 |
| Histogram gradient boosting | Random over pairs | 0.877 | 0.808 | 0.972 |
| Histogram gradient boosting | Anchor held out | 0.767 | 0.645 | 0.921 |
| Histogram gradient boosting | One component unseen | 0.799 | 0.692 | 0.938 |
| Histogram gradient boosting | Both components unseen | 0.700 | 0.533 | 0.859 |


**Table R19.** Hyperparameters selected by the inner loop of each outer training fold

| Model family | Protocol | Fold | Training pairs | Selected setting | Inner ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | Random over pairs | 1 | 6205 | {"C": 10.0} | 0.842 |
| Logistic regression | Random over pairs | 2 | 6205 | {"C": 10.0} | 0.845 |
| Logistic regression | Random over pairs | 3 | 6206 | {"C": 10.0} | 0.842 |
| Logistic regression | Random over pairs | 4 | 6206 | {"C": 1.0} | 0.843 |
| Logistic regression | Random over pairs | 5 | 6206 | {"C": 10.0} | 0.842 |
| Logistic regression | Anchor held out | 1 | 6482 | {"C": 1.0} | 0.807 |
| Logistic regression | Anchor held out | 2 | 6214 | {"C": 1.0} | 0.808 |
| Logistic regression | Anchor held out | 3 | 5708 | {"C": 1.0} | 0.793 |
| Logistic regression | Anchor held out | 4 | 5994 | {"C": 0.1} | 0.823 |
| Logistic regression | Anchor held out | 5 | 6630 | {"C": 0.1} | 0.838 |
| Logistic regression | One component unseen | 1 | 5225 | {"C": 10.0} | 0.836 |
| Logistic regression | One component unseen | 2 | 4683 | {"C": 10.0} | 0.774 |
| Logistic regression | One component unseen | 3 | 5321 | {"C": 1.0} | 0.828 |
| Logistic regression | One component unseen | 4 | 4442 | {"C": 1.0} | 0.806 |
| Logistic regression | One component unseen | 5 | 5156 | {"C": 1.0} | 0.852 |
| Logistic regression | Both components unseen | 1 | 5225 | {"C": 0.1} | 0.781 |
| Logistic regression | Both components unseen | 2 | 4683 | {"C": 0.1} | 0.746 |
| Logistic regression | Both components unseen | 3 | 5321 | {"C": 0.1} | 0.809 |
| Logistic regression | Both components unseen | 4 | 4442 | {"C": 0.1} | 0.760 |
| Logistic regression | Both components unseen | 5 | 5156 | {"C": 10.0} | 0.825 |
| Gaussian naive Bayes | Random over pairs | 1 | 6205 | {} | 0.767 |
| Gaussian naive Bayes | Random over pairs | 2 | 6205 | {} | 0.761 |
| Gaussian naive Bayes | Random over pairs | 3 | 6206 | {} | 0.759 |
| Gaussian naive Bayes | Random over pairs | 4 | 6206 | {} | 0.763 |
| Gaussian naive Bayes | Random over pairs | 5 | 6206 | {} | 0.755 |
| Gaussian naive Bayes | Anchor held out | 1 | 6482 | {} | 0.741 |
| Gaussian naive Bayes | Anchor held out | 2 | 6214 | {} | 0.750 |
| Gaussian naive Bayes | Anchor held out | 3 | 5708 | {} | 0.733 |
| Gaussian naive Bayes | Anchor held out | 4 | 5994 | {} | 0.749 |
| Gaussian naive Bayes | Anchor held out | 5 | 6630 | {} | 0.763 |
| Gaussian naive Bayes | One component unseen | 1 | 5225 | {} | 0.759 |
| Gaussian naive Bayes | One component unseen | 2 | 4683 | {} | 0.721 |
| Gaussian naive Bayes | One component unseen | 3 | 5321 | {} | 0.758 |
| Gaussian naive Bayes | One component unseen | 4 | 4442 | {} | 0.747 |
| Gaussian naive Bayes | One component unseen | 5 | 5156 | {} | 0.775 |
| Gaussian naive Bayes | Both components unseen | 1 | 5225 | {} | 0.720 |
| Gaussian naive Bayes | Both components unseen | 2 | 4683 | {} | 0.741 |
| Gaussian naive Bayes | Both components unseen | 3 | 5321 | {} | 0.763 |
| Gaussian naive Bayes | Both components unseen | 4 | 4442 | {} | 0.731 |
| Gaussian naive Bayes | Both components unseen | 5 | 5156 | {} | 0.752 |
| Random forest | Random over pairs | 1 | 6205 | {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1} | 0.960 |
| Random forest | Random over pairs | 2 | 6205 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.955 |
| Random forest | Random over pairs | 3 | 6206 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.962 |
| Random forest | Random over pairs | 4 | 6206 | {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1} | 0.958 |
| Random forest | Random over pairs | 5 | 6206 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.953 |
| Random forest | Anchor held out | 1 | 6482 | {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1} | 0.908 |
| Random forest | Anchor held out | 2 | 6214 | {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1} | 0.913 |
| Random forest | Anchor held out | 3 | 5708 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.878 |
| Random forest | Anchor held out | 4 | 5994 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.905 |
| Random forest | Anchor held out | 5 | 6630 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.893 |
| Random forest | One component unseen | 1 | 5225 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.910 |
| Random forest | One component unseen | 2 | 4683 | {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1} | 0.891 |
| Random forest | One component unseen | 3 | 5321 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.913 |
| Random forest | One component unseen | 4 | 4442 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.906 |
| Random forest | One component unseen | 5 | 5156 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.917 |
| Random forest | Both components unseen | 1 | 5225 | {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1} | 0.828 |
| Random forest | Both components unseen | 2 | 4683 | {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1} | 0.840 |
| Random forest | Both components unseen | 3 | 5321 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.848 |
| Random forest | Both components unseen | 4 | 4442 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.826 |
| Random forest | Both components unseen | 5 | 5156 | {"n_estimators": 600, "max_features": "sqrt", "min_samples_leaf": 1} | 0.843 |
| Extremely randomised trees | Random over pairs | 1 | 6205 | {"n_estimators": 600, "max_features": 0.3} | 0.956 |
| Extremely randomised trees | Random over pairs | 2 | 6205 | {"n_estimators": 300, "max_features": "sqrt"} | 0.952 |
| Extremely randomised trees | Random over pairs | 3 | 6206 | {"n_estimators": 300, "max_features": 0.3} | 0.960 |
| Extremely randomised trees | Random over pairs | 4 | 6206 | {"n_estimators": 300, "max_features": 0.3} | 0.957 |
| Extremely randomised trees | Random over pairs | 5 | 6206 | {"n_estimators": 300, "max_features": 0.3} | 0.953 |
| Extremely randomised trees | Anchor held out | 1 | 6482 | {"n_estimators": 600, "max_features": 0.3} | 0.911 |
| Extremely randomised trees | Anchor held out | 2 | 6214 | {"n_estimators": 300, "max_features": "sqrt"} | 0.924 |
| Extremely randomised trees | Anchor held out | 3 | 5708 | {"n_estimators": 600, "max_features": "sqrt"} | 0.881 |
| Extremely randomised trees | Anchor held out | 4 | 5994 | {"n_estimators": 600, "max_features": "sqrt"} | 0.913 |
| Extremely randomised trees | Anchor held out | 5 | 6630 | {"n_estimators": 600, "max_features": 0.3} | 0.900 |
| Extremely randomised trees | One component unseen | 1 | 5225 | {"n_estimators": 600, "max_features": 0.3} | 0.926 |
| Extremely randomised trees | One component unseen | 2 | 4683 | {"n_estimators": 600, "max_features": 0.3} | 0.900 |
| Extremely randomised trees | One component unseen | 3 | 5321 | {"n_estimators": 600, "max_features": 0.3} | 0.919 |
| Extremely randomised trees | One component unseen | 4 | 4442 | {"n_estimators": 600, "max_features": 0.3} | 0.912 |
| Extremely randomised trees | One component unseen | 5 | 5156 | {"n_estimators": 300, "max_features": 0.3} | 0.926 |
| Extremely randomised trees | Both components unseen | 1 | 5225 | {"n_estimators": 300, "max_features": 0.3} | 0.858 |
| Extremely randomised trees | Both components unseen | 2 | 4683 | {"n_estimators": 300, "max_features": "sqrt"} | 0.869 |
| Extremely randomised trees | Both components unseen | 3 | 5321 | {"n_estimators": 600, "max_features": 0.3} | 0.858 |
| Extremely randomised trees | Both components unseen | 4 | 4442 | {"n_estimators": 600, "max_features": 0.3} | 0.844 |
| Extremely randomised trees | Both components unseen | 5 | 5156 | {"n_estimators": 300, "max_features": "sqrt"} | 0.867 |
| Histogram gradient boosting | Random over pairs | 1 | 6205 | {"learning_rate": 0.1, "max_leaf_nodes": 31, "l2_regularization": 0.0} | 0.966 |
| Histogram gradient boosting | Random over pairs | 2 | 6205 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 0.0} | 0.966 |
| Histogram gradient boosting | Random over pairs | 3 | 6206 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 0.0} | 0.970 |
| Histogram gradient boosting | Random over pairs | 4 | 6206 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 0.0} | 0.966 |
| Histogram gradient boosting | Random over pairs | 5 | 6206 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 0.0} | 0.963 |
| Histogram gradient boosting | Anchor held out | 1 | 6482 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 1.0} | 0.913 |
| Histogram gradient boosting | Anchor held out | 2 | 6214 | {"learning_rate": 0.1, "max_leaf_nodes": 31, "l2_regularization": 1.0} | 0.924 |
| Histogram gradient boosting | Anchor held out | 3 | 5708 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 1.0} | 0.878 |
| Histogram gradient boosting | Anchor held out | 4 | 5994 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 1.0} | 0.905 |
| Histogram gradient boosting | Anchor held out | 5 | 6630 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 0.0} | 0.900 |
| Histogram gradient boosting | One component unseen | 1 | 5225 | {"learning_rate": 0.1, "max_leaf_nodes": 31, "l2_regularization": 1.0} | 0.915 |
| Histogram gradient boosting | One component unseen | 2 | 4683 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 1.0} | 0.888 |
| Histogram gradient boosting | One component unseen | 3 | 5321 | {"learning_rate": 0.1, "max_leaf_nodes": 31, "l2_regularization": 1.0} | 0.913 |
| Histogram gradient boosting | One component unseen | 4 | 4442 | {"learning_rate": 0.1, "max_leaf_nodes": 31, "l2_regularization": 1.0} | 0.915 |
| Histogram gradient boosting | One component unseen | 5 | 5156 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 0.0} | 0.932 |
| Histogram gradient boosting | Both components unseen | 1 | 5225 | {"learning_rate": 0.1, "max_leaf_nodes": 31, "l2_regularization": 0.0} | 0.838 |
| Histogram gradient boosting | Both components unseen | 2 | 4683 | {"learning_rate": 0.1, "max_leaf_nodes": 63, "l2_regularization": 1.0} | 0.829 |
| Histogram gradient boosting | Both components unseen | 3 | 5321 | {"learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 0.0} | 0.854 |
| Histogram gradient boosting | Both components unseen | 4 | 4442 | {"learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 0.0} | 0.827 |
| Histogram gradient boosting | Both components unseen | 5 | 5156 | {"learning_rate": 0.05, "max_leaf_nodes": 63, "l2_regularization": 1.0} | 0.865 |


**Table R20.** Solvation checks on the component SMILES. These counts establish that no record stands in for a hydrate or solvate; they do not establish that the crystal form behind a positive record is unsolvated

| Quantity | Count |
|---|---|
| Distinct component molecules | 4342 |
| Components that are water | 0 |
| Components that are a common laboratory solvent | 1 |
| Component SMILES with more than one fragment | 0 |
| Components with three or fewer heavy atoms | 13 |


**Table R21.** A pair graph neural network implemented for this work, under the four protocols on the same curated table. It is a re-implementation in the architectural family of the published models and is not either of them

| Protocol | Folds | Balanced acc. | MCC | ROC-AUC |
|---|---|---|---|---|
| Random over pairs | 5 | 0.919 | 0.762 | 0.979 |
| Anchor held out | 5 | 0.896 | 0.722 | 0.968 |
| One component unseen | 5 | 0.869 | 0.687 | 0.949 |
| Both components unseen | 5 | 0.852 | 0.612 | 0.922 |


**Table R22.** Balanced accuracy under a random split over pairs and under the component-disjoint protocol, and the penalty between them, for every representation evaluated in this work. All rows use the same five partitions, so the penalties are paired. For the two neural rows the value is the mean over repeated weight initializations, with the standard deviation over those runs where there is more than one; the partitions are identical across runs. A penalty is read together with the random-split score beside it: the two weakest rows lose little because they learn little

| Model | Representation | Runs | Random | Component-disjoint | Penalty |
|---|---|---|---|---|---|
| Random forest | Per-molecule descriptors | 1 | 0.849 | 0.664 | 0.185 |
| Extremely randomized trees | Per-molecule descriptors | 1 | 0.859 | 0.688 | 0.171 |
| Histogram gradient boosting | Per-molecule descriptors | 1 | 0.877 | 0.700 | 0.177 |
| Logistic regression | Per-molecule descriptors | 1 | 0.622 | 0.590 | 0.032 |
| Gaussian naive Bayes | Per-molecule descriptors | 1 | 0.678 | 0.668 | 0.010 |
| Fingerprint network | Morgan fingerprints only | 4 | 0.928 ± 0.001 | 0.707 ± 0.012 | 0.220 ± 0.013 |
| Pair graph network | Molecular graphs with descriptors | 5 | 0.921 ± 0.004 | 0.816 ± 0.021 | 0.105 ± 0.023 |
