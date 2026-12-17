# Customer Segmentation and Insurance Claim Prediction in Python: K-Means, Hierarchical Clustering, CART, Random Forest and ANN

**A two-part data mining project. Part 1 segments 210 credit-card customers with hierarchical, agglomerative and K-Means clustering and suggests a promotion strategy per segment. Part 2 predicts travel-insurance claims for about 3,000 policies with CART, Random Forest and a neural network (MLP), and Random Forest wins with 78% accuracy and 0.814 AUC.**

---

## What this project does

| Part | Data | Goal | Methods |
|---|---|---|---|
| 1 | `bank_marketing_part1_Data.csv`: 210 customers × 7 (spending, advance payments, current balance, credit limit, min payment…) | Find customer segments and target offers | StandardScaler, Ward dendrogram, agglomerative clustering, K-Means with elbow and silhouette |
| 2 | `insurance_part2_data.csv`: 3,000 tour-insurance policies (2,861 after removing duplicates): agency, type, product, destination, commission, sales, duration, age | Predict `Claimed` (Yes/No) | Encoding, 70/30 split, CART, Random Forest, MLPClassifier, tuned with GridSearchCV |

## Workflow

```mermaid
flowchart LR
    subgraph P1["Part 1 · Clustering"]
        B[bank data] --> S1[EDA + scaling] --> H["Hierarchical (Ward)<br/>dendrogram"] & K["K-Means<br/>elbow + silhouette"] --> SEG["2 segments<br/>→ offers"]
    end
    subgraph P2["Part 2 · Classification"]
        I[insurance data] --> S2["EDA · drop duplicates<br/>encode · 70/30 split"] --> CART & RF["Random Forest 🏆"] & ANN["ANN (MLP)"] --> CMP["Accuracy · recall · AUC"]
    end
```

## Prerequisites

- Python 3.9+ and Jupyter
- `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`

## Setup and run

```bash
git clone https://github.com/deept-agl/data-mining-clustering-and-classification.git
cd data-mining-clustering-and-classification
pip install pandas numpy scipy scikit-learn matplotlib seaborn jupyter
jupyter notebook DM_Project_DeeptiAgrawal.ipynb
```

Both CSVs are in the repo and the notebook reads them from the same folder. The written report is `DM_ProjectReport_DeeptiAgrawal.docx`.

## Results

**Clustering:** every method agrees on **2 segments**.
- High spenders with high advance payments and credit limits → premium cards, higher limits, loyalty rewards.
- Low spenders with lower limits → cashback and utility-bill offers; don't raise their limits.

**Claim prediction (test set)**

| Model | Accuracy | Recall | AUC |
|---|---|---|---|
| CART | 77% | 52% | 0.791 |
| Neural network | 76% | 50% | 0.804 |
| **Random Forest** | **78%** | **58%** | **0.814** |

Claims are highest for airline agencies with Gold and Silver plans. Most sales are online.

## Troubleshooting

| Problem | Fix |
|---|---|
| Scores differ a bit from the table | Set `random_state` in the split and the models for repeatable results. |
| MLP convergence warning | Raise `max_iter` or scale the features before the MLP. |

## What you'll learn

- Scaling before distance-based clustering, and picking k with elbow and silhouette
- Reading dendrograms
- Tuning tree models and neural networks with GridSearchCV, and comparing with ROC/AUC
## More from DeeptiBuilds

I build real Snowflake, data engineering and Gen AI projects every week and share the code here.

[![YouTube](https://img.shields.io/badge/YouTube-@DeeptiBuilds-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/@DeeptiBuilds)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Deepti%20Agrawal-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/deeptiagrawal29)
[![Medium](https://img.shields.io/badge/Medium-Articles-000000?style=for-the-badge&logo=medium&logoColor=white)](https://medium.com/@deepti.agl2912)

If this helped, a ⭐ on the repo helps other people find it.
