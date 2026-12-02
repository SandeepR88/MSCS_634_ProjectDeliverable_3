# MSCS 634 – Deliverable 3: Classification, Clustering, and Pattern Mining

## Project overview

This project applies supervised and unsupervised machine-learning techniques and association-rule mining to the UCI Early Stage Diabetes Risk Prediction dataset. The notebook uses 520 questionnaire records with 16 predictor variables and a binary target (`class`). The class distribution is 320 positive and 200 negative records. The analysis includes preprocessing, an 80/20 stratified train-test split, Decision Tree and K-Nearest Neighbors (KNN) classification, KNN hyperparameter tuning, K-Means clustering, PCA visualization, and Apriori pattern mining.

## Key classification insights

The baseline Decision Tree performed best in the initial comparison, achieving **97.12% accuracy** and **0.976 F1-score** for the positive class. Baseline KNN achieved **93.27% accuracy** and **0.9431 F1-score**.

Five-fold stratified cross-validation selected a tuned KNN configuration of **5 neighbors**, **distance weighting**, and **Manhattan distance**. Its mean cross-validation F1 was **0.9663**. On the held-out test set, tuned KNN achieved:

- Accuracy: **93.27%**
- Positive-class precision: **0.98**
- Positive-class recall: **0.91**
- Positive-class F1-score: **0.9431**
- ROC-AUC: **0.9816**

The test confusion matrix contained 58 true positives, 6 false negatives, 39 true negatives, and 1 false positive. This indicates strong positive prediction precision and good overall discrimination, but also shows that the model missed six positive cases. In a screening-oriented application, false negatives must be considered carefully. The Decision Tree had the stronger baseline metrics; a fair model selection process would tune and validate it under the same procedure before deciding which model to deploy.

## Key clustering insights

K-Means was evaluated for values of *k* from 2 to 6. The highest silhouette score was obtained at **k=2**, with a score of **0.1917**. The relatively low silhouette score suggests that the groups are not sharply separated and that questionnaire response profiles overlap.

Cluster 0 contained 207 positive and 39 negative records; Cluster 1 contained 113 positive and 161 negative records. One cluster was more associated with positive labels, while the other contained more negative labels, but neither cluster represented a single class. The PCA plot is a two-dimensional summary of the encoded features and should be interpreted as a visualization, not proof of distinct clinical subgroups.

## Key pattern-mining insights

Apriori identified **3,909 frequent itemsets** at minimum support 0.08 and itemset length up to three. Rules were filtered using minimum confidence 0.65 and minimum lift 1.0.

Rules involving **polyuria=yes** and **polydipsia=yes** were prominent among rules with a positive-class consequent. For example:

| Association rule | Support | Confidence | Lift |
|---|---:|---:|---:|
| `polydipsia=yes → class=positive, polyuria=yes` | 0.3712 | 0.8283 | 1.7726 |
| `polyuria=yes, polydipsia=yes → class=positive` | 0.3712 | 1.0000 | 1.6250 |

The second rule's confidence of 1.0 means all records matching that antecedent in this dataset had a positive label; it is not a guarantee about future records. Association rules describe co-occurrence and do not establish causation.

## Practical relevance and possible applications

The classification analysis illustrates how questionnaire data might support preliminary risk prioritization and help flag records for professional review. Tuned KNN's high positive-class precision may be relevant when reducing false alerts is important, while the six false negatives show that recall and the cost of missed cases must also be considered.

Clustering and pattern mining can support exploratory research by identifying broad response profiles and frequently co-occurring questionnaire items. Such findings may help researchers formulate hypotheses, examine questionnaire structure, or plan further data collection.

These are potential, not validated, clinical applications. The dataset is relatively small and questionnaire-based. The models have not been externally validated, calibrated for clinical decisions, or evaluated for fairness across populations. They must not be used to diagnose diabetes or guide treatment, and they do not replace professional medical assessment.

## Challenges and how they were addressed

- **Dataset dependency:** The UCI loader required `ucimlrepo`; it was installed in the active notebook environment.
- **Pipeline parameter names:** GridSearchCV required pipeline-qualified parameters such as `classifier__n_neighbors`, so the parameter grid was updated with the correct step prefix.
- **Windows multiprocessing:** Parallel GridSearchCV workers caused a subprocess import error. Setting `n_jobs=1` allowed the search to run sequentially.
- **Missing notebook variables and execution order:** Variables such as `param_grid` and `best_prob` were undefined after out-of-order execution or kernel restart. Running the notebook from top to bottom and explicitly calculating predicted probabilities resolved this.
- **Preprocessor step naming:** The model pipeline used the step name `prep`; clustering was made independent of that name by fitting the preprocessing transformer directly to the full feature dataset.
- **Cautious interpretation:** The low silhouette score and mixed class labels in the clusters were reported as evidence of overlap. Pattern-mining rules were interpreted as descriptive associations, not causal relationships.

## Conclusion

The project demonstrates an end-to-end workflow for classification, clustering, and pattern mining. The Decision Tree achieved the best baseline classification performance, tuned KNN showed strong discrimination (ROC-AUC 0.9816), K-Means revealed two overlapping response-profile groups, and Apriori identified frequent combinations involving polyuria and polydipsia. The findings illustrate the analytical value of machine learning for questionnaire data while underscoring the need for external validation, careful error analysis, and human oversight before any real-world application.

## Dataset

UCI Machine Learning Repository: Early Stage Diabetes Risk Prediction. The notebook retrieves dataset ID 529 using `ucimlrepo`. Internet access is required for the initial download.

**Disclaimer:** Educational data analysis only. This project is not a medical diagnostic system and should not be used for clinical decisions.
