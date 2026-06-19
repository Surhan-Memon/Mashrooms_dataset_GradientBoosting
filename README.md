# Mushroom Classification — Gradient Boosting (Perfect Accuracy)

A machine learning project that classifies mushrooms as **Edible (e)** or **Poisonous (p)**
using a tuned Gradient Boosting Classifier, achieving **100% test accuracy**.

---

## Dataset

- **File:** `mushrooms.csv`
- **Size:** 8,124 samples, 23 categorical columns
- **Target:** `class` → `e` (Edible) / `p` (Poisonous)
- **Features:** 22 categorical attributes (cap shape, odor, gill type, color, habitat, etc.)

---

## Preprocessing

- Dropped `class` from features → `X`
- **One-hot encoded** all categorical features with `pd.get_dummies(drop_first=True)`
- Split: **85% training / 15% test** (`test_size=0.15, random_state=101`)

---

## Model — Gradient Boosting + GridSearchCV

```python
GradientBoostingClassifier()

param_grid = {
    'n_estimators':  [50, 100],
    'learning_rate': [0.1, 0.05, 0.2],
    'max_depth':     [3, 4, 5]
}
GridSearchCV(gb_model, param_grid, cv=5)
```

- Searched **18 hyperparameter combinations** with 5-fold cross-validation

### Best Parameters Found
n_estimators  = 100

learning_rate = 0.1

max_depth     = 3

---

##  Results — Perfect Classification

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| e (Edible) | 1.00 | 1.00 | 1.00 | 655 |
| p (Poisonous) | 1.00 | 1.00 | 1.00 | 564 |
| **Accuracy** | | | **1.00** | 1219 |

>  **Every single test sample classified correctly** — Gradient Boosting fully
> separates edible from poisonous mushrooms on this dataset.

---

## Feature Importance (Importance > 0.005)

```python
feat_import = grid.best_estimator_.feature_importances_
imp_feat = pd.DataFrame(index=X.columns, data=feat_import, columns=['Importance'])
imp_feat = imp_feat[imp_feat['Importance'] > 0.005]
```

Top contributing features, visualized with a sorted bar plot:

| Feature | Signal |
|---------|--------|
| `odor_n` | Strongest predictor |
| `stalk-root_c` | |
| `bruises_t` | |
| `stalk-surface-below-ring_y` | |
| `spore-print-color_r` | |
| `stalk-root_r` | |
| `odor_l` | |
| `odor_f` | |
| `gill-spacing_w` | |
| `gill-size_n` | |
| `odor_p` | |
| `spore-print-color_h` | Lowest among the significant set |

> **Odor** and **spore print color** again dominate — consistent with the AdaBoost
> analysis, reinforcing that smell and spore characteristics are the most reliable
> biological indicators of mushroom toxicity.

---

## Libraries Used

- `numpy`, `pandas` — data handling
- `matplotlib`, `seaborn` — visualization (barplot)
- `scikit-learn`:
  - `GradientBoostingClassifier`
  - `GridSearchCV`
  - `train_test_split`
  - `classification_report`, `confusion_matrix`, `ConfusionMatrixDisplay`

---

## Key Takeaways

| Metric | Value |
|--------|-------|
| Best n_estimators | 100 |
| Best learning_rate | 0.1 |
| Best max_depth | 3 |
| Test Accuracy | **100%** |
| Top feature | `odor_n` |

> **Lesson:** Gradient Boosting's sequential error-correction (each tree fixes the
> previous tree's mistakes) outperformed the single-stump AdaBoost model,
> achieving a perfect classification score on this dataset.

> ⚠️ **Note:** 100% accuracy is a sign this dataset is highly separable
> (a known characteristic of the UCI Mushroom dataset) — on noisier real-world
> data, perfect scores like this would warrant checking for data leakage.
