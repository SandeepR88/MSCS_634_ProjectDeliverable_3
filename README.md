# MSCS 634 – Project Deliverable 3
## Classification, Clustering, and Pattern Mining

This project applies supervised classification, unsupervised customer segmentation, and association-rule mining to the **Online Retail** transactional dataset.

## Dataset and preparation

The dataset contains online retail transactions from December 2010 through December 2011. The workbook initially contained **541,909 rows and 8 columns**. The notebook removed **5,268 exact duplicate rows** and retained **536,641 rows** after duplicate removal and required-field filtering. The positive-sales subset contained **524,878 rows**, representing **19,960 unique sales invoices** and **4,338 customers with known CustomerIDs**.

Cancelled or negative-quantity transactions were excluded from positive-sales analyses. Revenue was calculated at line level as quantity multiplied by unit price. Customer-level RFM analysis used transactions with known customer IDs.

## 1. Classification: high-value invoice identification

### Approach

The modeling unit was one invoice. The target, `HighValue`, was set to 1 when invoice revenue was greater than or equal to the median invoice revenue and 0 otherwise. The median threshold was **£303.30**. The resulting classes were nearly balanced: **50.015% high-value** and **49.985% not high-value**.

The predictors included invoice line count, number of unique products, total quantity, mean/median/maximum unit price, invoice hour, day of week, month, weekend indicator, and country. `InvoiceRevenue` was excluded because it directly defines the target. Numeric missing values were median-imputed and standardized; country was most-frequent-imputed and one-hot encoded. Preprocessing was fitted within pipelines to avoid fitting transformations on the held-out test set.

Two classifiers were compared:

- **Decision Tree**, tuned using `GridSearchCV` with five-fold stratified cross-validation and F1 scoring.
- **k-Nearest Neighbors (k-NN)** with `k=7` and distance weighting as a baseline. k-NN was not hyperparameter-tuned in this notebook.

The Decision Tree grid tested maximum depth `[3, 5, 8, None]`, minimum split size `[2, 10, 25]`, minimum leaf size `[1, 5, 10]`, and split criterion `gini` or `entropy`.

### Results

A stratified 80/20 random split produced **15,968 training invoices** and **3,992 test invoices**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Tuned Decision Tree | **0.8968** | 0.8830 | 0.9149 | **0.8987** | **0.9603** |
| k-NN (k=7) | 0.7660 | 0.7853 | 0.7326 | 0.7580 | 0.8457 |

The best Decision Tree configuration was:

- `criterion = gini`
- `max_depth = 8`
- `min_samples_leaf = 10`
- `min_samples_split = 25`

Its mean five-fold cross-validation F1 score was **0.8984**.

The Decision Tree confusion matrix counts were:

| | Predicted not high value | Predicted high value |
|---|---:|---:|
| Actual not high value | 1,753 (true negatives) | 242 (false positives) |
| Actual high value | 170 (false negatives) | 1,827 (true positives) |

The tuned Decision Tree was the stronger model on this test set. Its accuracy was approximately 89.7%, and its F1 score of 0.8987 indicates a strong balance between precision and recall. Its ROC-AUC of 0.9603 indicates strong ability to rank high-value invoices above lower-value invoices across classification thresholds. It identified 1,827 of 1,997 actual high-value invoices, while incorrectly flagging 242 lower-value invoices. k-NN missed 534 high-value invoices and had lower scores across the reported metrics.

### Interpretation and practical relevance

The Decision Tree is the preferred model for this specific task because it achieved the highest test F1 and ROC-AUC. A retailer could use invoice classifications to summarize completed invoice mix or prioritize service workflows after basket information is available. The balance between false positives and false negatives should be considered when setting an operating threshold.

**Important scope limitation:** this is not a pre-purchase or pre-checkout revenue forecast. The predictors describe the same completed invoice whose revenue determines the target. The model classifies invoice value using observed basket composition. To evaluate advance prediction, a new model would need predictors available before checkout and a chronological evaluation.

## 2. Clustering: customer segmentation with K-Means

### Approach

The notebook calculated customer-level RFM measures:

- **Recency:** days since the customer's last purchase, measured relative to the day after the final transaction date.
- **Frequency:** number of distinct invoices.
- **Monetary:** total recorded sales revenue.

The three RFM variables were transformed with `log1p` and standardized before K-Means. Candidate cluster counts from 2 through 6 were evaluated using silhouette scores.

### Results

| Number of clusters (K) | Silhouette score |
|---:|---:|
| 2 | **0.4328** |
| 3 | 0.3365 |
| 4 | 0.3375 |
| 5 | 0.3162 |
| 6 | 0.3124 |

The notebook selected **K=2**, which had the highest silhouette score among the tested values.

| Segment | Customers | Customer share | Median recency | Median frequency | Median monetary |
|---|---:|---:|---:|---:|---:|
| Cluster 0 – less-active, lower-spend | 2,672 | 61.6% | 96 days | 1 invoice | £363.08 |
| Cluster 1 – active, higher-spend | 1,666 | 38.4% | 16 days | 6 invoices | £2,061.08 |

For context, the overall customer medians were **51 days recency**, **2 invoices frequency**, and **£668.57 monetary value**.

### Interpretation and practical relevance

- **Cluster 0** customers purchased less recently, made fewer repeat purchases, and had lower historical spending than the overall customer medians. A retailer could test carefully targeted re-engagement or win-back communications for this group.
- **Cluster 1** customers purchased more recently, more frequently, and had higher historical spending. A retailer could test loyalty recognition, early access, or relevant complementary-product recommendations.

These names describe the observed historical RFM profiles, not customer motivation or guaranteed future behavior. Cluster numbers are arbitrary labels, not a ranking. The mean monetary values are higher than the medians, so spending is influenced by high-value customers and is likely right-skewed.

## 3. Pattern mining: Apriori association rules

### Approach

Each positive-sales invoice was treated as a basket, and each item was represented by its stock code. The notebook retained the **40 most frequent stock codes** to limit candidate generation. After removing baskets with none of those products, the analysis contained **13,569 non-empty invoices**.

Minimum support was **0.015**, equivalent to at least **204 invoices**. Frequent itemsets were generated up to length three. Rules were retained when confidence was at least **0.20** and lift was greater than **1.0**.

- **Support** is the proportion of retained baskets containing the itemset.
- **Confidence** is the proportion of baskets containing the antecedent that also contain the consequent.
- **Lift** compares the rule's confidence with the consequent's baseline support. Lift greater than 1 indicates positive co-occurrence relative to independence.

### Results

A total of **765 rules** met the selected confidence and lift filters. Examples among the strongest displayed rules were:

| If the invoice contains… | Then it also contains… | Support | Confidence | Lift |
|---|---|---:|---:|---:|
| ROSES REGENCY TEACUP AND SAUCER + JAM MAKING SET WITH JARS | GREEN REGENCY TEACUP AND SAUCER | 0.0154 | 0.8327 | **11.1535** |
| REGENCY CAKESTAND 3 TIER + ROSES REGENCY TEACUP AND SAUCER | GREEN REGENCY TEACUP AND SAUCER | 0.0301 | 0.7771 | **10.4097** |
| GREEN REGENCY TEACUP AND SAUCER | ROSES REGENCY TEACUP AND SAUCER | 0.0565 | 0.7572 | **9.6468** |
| ROSES REGENCY TEACUP AND SAUCER | GREEN REGENCY TEACUP AND SAUCER | 0.0565 | 0.7202 | **9.6468** |
| ALARM CLOCK BAKELIKE GREEN | ALARM CLOCK BAKELIKE RED | 0.0472 | 0.6531 | **8.4314** |

The first rule means that, among retained baskets containing both the Roses Regency teacup and saucer and the jam-making set, 83.27% also contained the Green Regency teacup and saucer. Its lift of 11.15 means this consequent appeared about 11.15 times as often as its baseline support would suggest under independence.

### Interpretation and practical relevance

The Regency tableware rules suggest a possible opportunity for coordinated product recommendations, themed bundles, or complementary-product merchandising. The lunch-bag and jumbo-bag combinations and the red/green alarm-clock association may also inform cross-selling tests or inventory coordination. The business should validate candidate recommendations on a later period and measure incremental conversion or revenue before deployment.

**Important scope limitation:** support is calculated over the filtered set of 13,569 baskets, not all invoices in the workbook. Restricting the analysis to the 40 most frequent stock codes can omit less common product combinations, and itemsets were limited to three products. A high lift can occur for a relatively uncommon combination, so support and confidence should also be considered. Association rules show co-occurrence, not causation; they do not prove that recommending one item will cause another item to be purchased.

## Overall conclusion

The results show that the tuned Decision Tree was substantially more effective than the selected k-NN baseline at classifying completed invoices into the dataset-defined high-value and lower-value groups. K-Means identified two distinguishable RFM segments: a larger less-active, lower-spend group and a smaller active, higher-spend group. Apriori identified strong co-purchase patterns, particularly among Regency-themed tableware.

Together, the methods offer complementary views of the retailer's transactions: classification summarizes invoice value from observed basket information, clustering groups customers by historical purchasing behavior, and association rules identify products that tend to appear together. These findings can guide further business experiments, but should not be treated as causal evidence or guaranteed predictions.

## Challenges and limitations

1. **Historical data:** the dataset covers one retailer from December 2010 to December 2011, so the findings may not generalize to current retail conditions.
2. **Target definition:** the £303.30 high-value threshold is the dataset median, not a universal commercial threshold.
3. **Predictor availability:** invoice features are derived from the completed invoice, so the classifier is not a pre-checkout forecast.
4. **Validation design:** the classification split is random rather than chronological. A later-period holdout is needed to assess future-period generalization.
5. **RFM skew and clustering choices:** log transformation and standardization reduce scale differences, but outliers and K-Means assumptions still affect the segments. Cluster IDs have no intrinsic ordering.
6. **Apriori computational scope:** limiting the item universe to 40 frequent stock codes and maximum itemset length three makes mining tractable but can omit other patterns.
7. **Interpretation of rules:** co-occurrence does not establish causality, and rules should be validated on later transactions before operational use.

## Responsible-use considerations

Customer IDs were used to aggregate customer behavior for RFM analysis, not as classification predictors or in individual-level reporting. In a real business setting, use data minimization, access controls, retention limits, and privacy safeguards. Avoid sensitive inference and evaluate whether targeted campaigns create unfair or disparate outcomes. Model outputs and segments should support human decisions rather than automatically determine access to service or customer treatment.

## Reference

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

Chen, D., Sain, S. L., & Guo, K. (2012). Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining. *Journal of Database Marketing & Customer Strategy Management, 19*, 197–208. https://doi.org/10.1057/dbm.2012.17

Han, J., Kamber,, M., & Pei, J. (2012). *Data mining: Concepts and techniques* (3rd ed.). Morgan Kaufmann.
