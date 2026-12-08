# 💳 Credit Card Fraud & Anomaly Detection System

An end-to-end machine learning project to detect fraudulent credit card transactions under extreme class imbalance, complete with a **Streamlit** web application for live single-transaction scoring, batch CSV screening, and feature insights.

---

## 📌 Project Overview
Credit card transactions are heavily skewed toward legitimate activity, making standard accuracy misleading. This project builds a leak-free machine learning pipeline using cost-sensitive classification and exports the trained model bundle for real-time inference via Streamlit.

---

## 📊 Dataset Summary
- **Source:** [Kaggle - Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Total Transactions:** `284,807`
- **Legitimate (`Class = 0`):** `284,315` (`99.83%`)
- **Fraudulent (`Class = 1`):** `492` (`0.173%`) — **1 fraud per 577 normal transactions**
- **Missing / Null Values:** `0`
- **Features (`31` columns):** `Time`, `V1`–`V28` (PCA-transformed features for privacy), `Amount`, and `Class`

> **Note:** `creditcard.csv` (~143 MB) is excluded from this repository via `.gitignore` due to GitHub's 100 MB file size limit. Download it from Kaggle and place it in the project root folder before running the notebook.

---

## 🛠️ ML Pipeline & Engineering Highlights
1. **Exploratory Data Analysis (EDA):** Verified data integrity (`0` nulls) and analyzed the `0.173%` minority class skew.
2. **Leak-Free Preprocessing:**
   - **Stratified 80/20 Split:** Preserves the `0.173%` fraud ratio (`227,845` training samples with `394` frauds; `56,962` testing samples with `98` frauds).
   - **Strict Featurization Ordering:** `RobustScaler` is fitted **only on the training set** (`Amount`, `Time`) and then applied to the test set to prevent data leakage and handle extreme outliers.
3. **Cost-Sensitive Models (`class_weight="balanced"`):**
   - **Baseline:** Logistic Regression
   - **Ensemble:** Random Forest (`n_estimators=100`, `max_depth=10`)
4. **Evaluation Strategy:** Evaluated using **PR-AUC (Precision-Recall AUC)**, **ROC-AUC**, **Recall**, **Precision**, **F1-Score**, and **Confusion Matrices** instead of raw accuracy.
5. **Explainability:** Extracted top predictive features via Random Forest `feature_importances_`.
6. **Deployment:** Saved model, scaler, and feature names into `fraud_detector_bundle.joblib` and built an interactive **Streamlit** dashboard (`app.py`).

---

## 🖥️ Streamlit Web App Features (`app.py`)
- **🔍 Live Single Transaction:** Load real normal/fraud samples (when `creditcard.csv` is present) or edit features manually to get instant Fraud Risk % and `APPROVED` / `DECLINED` status.
- **📂 Batch CSV Detection:** Upload a CSV file of transactions, filter flagged fraud rows, preview results, and download the full predictions CSV.
- **📊 Model Feature Insights:** Interactive Top 10 feature importance visualization.
- **⚙️ Configurable Decision Threshold (`0.05`–`0.95`):** Adjust the fraud probability cutoff live from the sidebar to balance Recall vs. Precision.

---

## 📁 Project Structure
```text
├── project.ipynb                 # End-to-end EDA, training, evaluation & model export
├── app.py                        # Streamlit web application
├── fraud_detector_bundle.joblib  # Saved Random Forest model, RobustScaler & feature names
├── requirements.txt              # Python dependencies
├── .gitignore                    # Excludes creditcard.csv and cache files
└── README.md                     # Project documentation
```

---

## ⚙️ Installation & Usage

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
pip install -r requirements.txt
```

### 2. Run the Training Notebook (Optional if using pre-saved `.joblib` bundle)
Download `creditcard.csv` from Kaggle into the project folder, then open and run:
```bash
jupyter notebook project.ipynb
```

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🧰 Tech Stack
- **Language:** Python 3.9+
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`LogisticRegression`, `RandomForestClassifier`, `RobustScaler`)
- **Visualization:** Matplotlib, Seaborn
- **Web App & Deployment:** Streamlit, Joblib
