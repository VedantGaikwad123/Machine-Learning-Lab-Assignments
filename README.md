# 🤖 Machine Learning Assignments

A collection of core Machine Learning algorithms implemented from scratch and using **scikit-learn**, covering supervised, unsupervised, and dimensionality reduction techniques.

---

## 📁 File Structure

```
ML/
│
├── PCA.py                  # Assignment 1 — Principal Component Analysis
├── Linear_Regression.py    # Assignment 2 — Linear Regression
├── Decision_Tree.py        # Assignment 3 — Decision Tree Classifier
├── Naive_Bayes.py          # Assignment 4 — Naïve Bayes (Spam Detection)
├── SVM.py                  # Assignment 5 — Support Vector Machine
├── KMeans_Clustering.py    # Assignment 6 — K-Means Clustering
├── DBSCAN.py               # Assignment 7 — DBSCAN Clustering
│
├── california_housing.csv  # Dataset used in PCA
├── letterdata.csv          # Dataset used in SVM
└── README.md               # Project documentation
```

---

## 📚 Assignments Overview

### 1. 🔷 PCA — Principal Component Analysis
**File:** `PCA.py`

Reduces the dimensionality of the **California Housing Dataset** from 8 features to 2 principal components using manual eigen decomposition.

**Key Steps:**
- Standardize data with `StandardScaler`
- Compute the **covariance matrix**
- Perform **eigen decomposition** (`np.linalg.eig`)
- Project data onto the top 2 eigenvectors
- Visualize the 2D projection colored by house value

**Libraries:** `numpy`, `pandas`, `scikit-learn`, `matplotlib`

---

### 2. 📈 Linear Regression
**File:** `Linear_Regression.py`

Finds the **best-fit line** for a dataset correlating hours spent driving with the risk of developing acute backache.

**Key Steps:**
- Define `x` (hours driving) and `y` (risk score)
- Fit `LinearRegression` model
- Extract slope (m) and intercept (c)
- Plot data points and the regression line

**Libraries:** `numpy`, `scikit-learn`, `matplotlib`

---

### 3. 🌳 Decision Tree Classifier
**File:** `Decision_Tree.py`

Predicts whether a customer will **buy a product** based on Age, Income, Gender, and Marital Status using a Decision Tree with **Information Gain (Entropy)**.

**Key Steps:**
- Encode categorical features with `LabelEncoder`
- Train `DecisionTreeClassifier(criterion='entropy')`
- Evaluate with **Confusion Matrix** and **Classification Report**
- Predict for a specific test case
- Visualize the tree structure and confusion matrix heatmap

**Libraries:** `pandas`, `scikit-learn`, `matplotlib`, `seaborn`

---

### 4. 📧 Naïve Bayes — Spam Detection
**File:** `Naive_Bayes.py`

Classifies email messages as **spam or ham** using a **Multinomial Naïve Bayes** classifier with Bag-of-Words text features.

**Key Steps:**
- Create a labeled message dataset
- Vectorize text using `CountVectorizer`
- Train `MultinomialNB` model
- Evaluate with Confusion Matrix and Accuracy
- Accept **user input** for live spam prediction

**Libraries:** `pandas`, `scikit-learn`

---

### 5. 🔵 SVM — Support Vector Machine
**File:** `SVM.py`

Classifies **letters (A–Z)** from 16 handwritten feature values using a **Linear SVM** kernel on the `letterdata.csv` dataset.

**Key Steps:**
- Load and split `letterdata.csv` (80/20 split)
- Train `SVC(kernel='linear')`
- Evaluate with Confusion Matrix, Classification Report, Accuracy
- Predict for a hardcoded user input feature vector

**Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`

---

### 6. 🔶 K-Means Clustering
**File:** `KMeans_Clustering.py`

Implements **K-Means from scratch** (no sklearn KMeans) to group customers by Age and Spending Score into 2 clusters.

**Key Steps:**
- Initialize centroids as the first `k` data points
- Iteratively assign points to the nearest centroid (Euclidean distance)
- Update centroids to the mean of each cluster (10 iterations)
- Predict the cluster for a new customer
- Visualize clusters with color-coded scatter plot

**Libraries:** `numpy`, `matplotlib`

---

### 7. 🟣 DBSCAN — Density-Based Clustering
**File:** `DBSCAN.py`

Applies **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) to customer data, automatically detecting clusters of arbitrary shape and labeling **outliers as noise**.

**Key Steps:**
- Generate a dataset with 3 dense groups + outlier points
- Standardize with `StandardScaler`
- Fit `DBSCAN(eps=0.5, min_samples=3)`
- Report number of clusters, noise points, and **Silhouette Score**
- Predict cluster membership for a new customer using nearest core point
- Visualize clusters and noise points with distinct markers

**Key Difference from K-Means:** DBSCAN does **not** require specifying the number of clusters in advance and naturally handles noise/outliers.

**Libraries:** `numpy`, `scikit-learn`, `matplotlib`

---

## ⚙️ Requirements

Install all dependencies with:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

| Package      | Purpose                              |
|-------------|--------------------------------------|
| `numpy`     | Numerical computations               |
| `pandas`    | Data loading and manipulation        |
| `scikit-learn` | ML models, metrics, preprocessing |
| `matplotlib`| Plotting and visualization           |
| `seaborn`   | Enhanced statistical plots           |

---

## 🚀 How to Run

Run any script directly with Python:

```bash
python PCA.py
python Linear_Regression.py
python Decision_Tree.py
python Naive_Bayes.py
python SVM.py
python KMeans_Clustering.py
python DBSCAN.py
```

> **Note:** `SVM.py` and `PCA.py` require `letterdata.csv` and the `california_housing` dataset (fetched automatically via scikit-learn), respectively.

---

## 🧠 Concepts Summary

| # | File | Algorithm | Type |
|---|------|-----------|------|
| 1 | `PCA.py` | Principal Component Analysis | Dimensionality Reduction |
| 2 | `Linear_Regression.py` | Linear Regression | Supervised — Regression |
| 3 | `Decision_Tree.py` | Decision Tree (Entropy) | Supervised — Classification |
| 4 | `Naive_Bayes.py` | Multinomial Naïve Bayes | Supervised — Classification |
| 5 | `SVM.py` | Support Vector Machine | Supervised — Classification |
| 6 | `KMeans_Clustering.py` | K-Means Clustering | Unsupervised — Clustering |
| 7 | `DBSCAN.py` | DBSCAN | Unsupervised — Clustering |

---

*Machine Learning Lab Assignments*
