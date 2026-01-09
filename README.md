# 📊 Customer Churn Prediction - Complete Machine Learning Project

A **production-ready** customer churn prediction system for the Telecom industry, built following real-world data science best practices.

---

## 🎯 Project Overview

This project predicts customer churn using machine learning to help telecom companies:
- ✅ Identify customers at risk of churning
- ✅ Implement targeted retention strategies
- ✅ Reduce customer acquisition costs
- ✅ Increase customer lifetime value
- ✅ Optimize marketing spend

### Problem Type
**Binary Classification**: Predict whether a customer will churn (Yes/No)

### Business Value
- **Cost Savings**: Acquiring new customers is 5-25x more expensive than retention
- **Revenue Protection**: Early identification enables proactive intervention
- **Customer Experience**: Personalized engagement improves satisfaction

---

## 📁 Project Structure

The project is organized into **5 separate Jupyter Notebooks**, each covering a distinct phase of the ML pipeline:

```
Churn prediction/
│
├── env/
├── 1_eda.ipynb                          # Exploratory Data Analysis
├── 2_preprocessing.ipynb                # Data Preprocessing
├── 3_model_comparison.ipynb             # Model Training & Comparison
├── 4_prediction.ipynb                   # Final Predictions & Insights
├── 5_hyperparameter_tuning.ipynb        # Automated Hyperparameter Tuning (Optuna)
│
├── Customer-Churn.csv # Dataset (download separately)
│
├── preprocessed_data/                   # Generated preprocessed data
│   ├── X_train.pkl
│   ├── X_test.pkl
│   ├── y_train.pkl
│   ├── y_test.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   └── feature_names.pkl
│
├── trained_models/                      # Saved models and results
│   ├── logistic_regression_smote.pkl
│   ├── logistic_regression_tuned.pkl
│   ├── decision_tree_smote.pkl
│   ├── random_forest_tuned.pkl
│   ├── random_forest_smote.pkl
│   ├── xgboost_smote.pkl
│   ├── xgboost_tuned.pkl
│   ├── comparison_without_smote.csv
│   ├── comparison_with_smote.csv
│   ├── comparison_tuned_models.csv
│   ├── tuning_results_lr.json
│   ├── tuning_results_rf.json
│   └── tuning_results_xgb.json
│
├── .gitignore
├── requirements.txt
└── README.md                            # This file
```

---

## 📓 Notebook Descriptions

### 1️⃣ `1_eda.ipynb` - Exploratory Data Analysis

**Purpose**: Understand the data and discover patterns

**Key Sections**:
- ✅ Problem definition and business context
- ✅ Dataset loading and initial exploration
- ✅ Missing value analysis
- ✅ Summary statistics
- ✅ Target variable distribution
- ✅ Univariate analysis (numerical & categorical features)
- ✅ Bivariate analysis (churn vs features)
- ✅ Correlation heatmap
- ✅ Key insights and visualizations

**Output**: Deep understanding of data patterns and churn drivers

---

### 2️⃣ `2_preprocessing.ipynb` - Data Preprocessing

**Purpose**: Clean and prepare data for machine learning

**Key Sections**:
- ✅ Data type handling (TotalCharges conversion)
- ✅ Missing value imputation
- ✅ Dropping unnecessary columns (customerID)
- ✅ Feature encoding (Label + One-Hot encoding)
- ✅ Feature scaling (StandardScaler)
- ✅ Train-test split (80-20)
- ✅ Class imbalance analysis
- ✅ Data persistence (saving for next notebooks)

**Output**: Clean, scaled, and split datasets ready for modeling

---

### 3️⃣ `3_model_comparison.ipynb` - Model Training & Comparison

**Purpose**: Train and compare multiple machine learning models

**Key Sections**:

**Phase 1: Models WITHOUT SMOTE**
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- XGBoost Classifier

**Phase 2: Apply SMOTE**
- Synthetic Minority Over-sampling Technique
- Balance training data

**Phase 3: Models WITH SMOTE**
- Same 4 models retrained on balanced data

**Phase 4: Comprehensive Comparison**
- Side-by-side performance metrics
- Visual comparisons (bar plots, ROC curves)
- Overfitting/underfitting analysis
- Metric importance discussion

**Output**: Best performing model selected based on business criteria (Recall + F1-Score)

---

### 4️⃣ `4_prediction.ipynb` - Final Predictions & Business Insights

**Purpose**: Use the best model for predictions and derive business value

**Key Sections**:
- ✅ Best model selection with justification
- ✅ Feature importance analysis
- ✅ Predictions on sample customers
- ✅ Risk level segmentation (High/Medium/Low)
- ✅ Business implementation strategy
- ✅ Retention campaign framework
- ✅ ROI calculation examples
- ✅ Production deployment guidelines
- ✅ Limitations and future improvements
- ✅ Conclusion and recommendations

**Output**: Production-ready prediction system with business strategy

---

## 🛠️ Technologies Used

### Core Libraries
```python
# Data Analysis
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning - Algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Machine Learning - Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Machine Learning - Evaluation
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

# Handling Imbalanced Data
from imblearn.over_sampling import SMOTE

# Persistence
import pickle
```

---

## 📥 Dataset

### Download Dataset
Download the **Telco Customer Churn** dataset from Kaggle:
- **URL**: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **File**: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size**: ~950 KB
- **Rows**: 7,043 customers
- **Columns**: 21 features

### Dataset Features

**Demographics**:
- `customerID`: Unique customer identifier
- `gender`: Male/Female
- `SeniorCitizen`: Whether customer is senior (0/1)
- `Partner`: Whether customer has partner (Yes/No)
- `Dependents`: Whether customer has dependents (Yes/No)

**Services**:
- `tenure`: Number of months with company
- `PhoneService`: Phone service subscription (Yes/No)
- `MultipleLines`: Multiple phone lines (Yes/No/No phone service)
- `InternetService`: Internet service provider (DSL/Fiber optic/No)
- `OnlineSecurity`: Online security add-on (Yes/No/No internet service)
- `OnlineBackup`: Online backup add-on (Yes/No/No internet service)
- `DeviceProtection`: Device protection add-on (Yes/No/No internet service)
- `TechSupport`: Tech support add-on (Yes/No/No internet service)
- `StreamingTV`: TV streaming service (Yes/No/No internet service)
- `StreamingMovies`: Movie streaming service (Yes/No/No internet service)

**Account Information**:
- `Contract`: Contract type (Month-to-month/One year/Two year)
- `PaperlessBilling`: Paperless billing (Yes/No)
- `PaymentMethod`: Payment method (Electronic check/Mailed check/Bank transfer/Credit card)
- `MonthlyCharges`: Monthly charges (numeric)
- `TotalCharges`: Total charges (numeric)

**Target Variable**:
- `Churn`: Whether customer churned (Yes/No)

---

## 🚀 How to Run

### Prerequisites
1. **Python 3.7+** installed
2. **Jupyter Notebook** or **JupyterLab**
3. Required libraries (see Installation below)

### Installation

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install required packages
pip install numpy pandas matplotlib seaborn scikit-learn xgboost imbalanced-learn jupyter optuna,
```

### Running the Notebooks

**Execute notebooks in order**:

```bash
# Start Jupyter Notebook
jupyter notebook

# Then open and run in sequence:
# 1. 1_eda.ipynb
# 2. 2_preprocessing.ipynb
# 3. 3_model_comparison.ipynb
# 4. 4_prediction.ipynb
# 5. (Optional) 5_hyperparameter_tuning.ipynb
```

**Important**: 
- ⚠️ Run notebooks **in order** (1 → 2 → 3 → 4)
- ⚠️ Each notebook depends on outputs from previous ones
- ⚠️ Make sure dataset CSV is in the same directory

---

## 📊 Key Results

### Model Performance (WITH SMOTE)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **XGBoost** | ~0.77 | ~0.55 | ~0.62 | ~0.59 | ~0.83 |
| **Random Forest** | ~0.75 | ~0.55 | ~0.62 | ~0.60 | ~0.84 | 
| **Logistic Regression** | 0.73 | 0.50| 0.79 | 0.61 | 0.84 |
| **Decision Tree** | ~0.73 | ~0.49 | ~0.66 | ~0.56 | ~0.77 |

*Note: Actual values depend on specific run due to randomness. Run the notebooks to see exact results.*

### Key Insights

🔑 **Top Churn Predictors**:
1. Contract Type (Month-to-month highest risk)
2. Tenure (New customers more likely to churn)
3. Total Charges / Monthly Charges
4. Payment Method (Electronic check riskier)
5. Tech Support & Online Security services

📈 **Business Impact**:
- SMOTE improves **Recall by 15-20%**
- High Recall crucial for catching churners
- Estimated **ROI: 400-600%** on retention campaigns

---

## 💡 Business Recommendations

### 1. Customer Segmentation by Risk

```
🔴 HIGH RISK (>70% churn probability)
   → Immediate personal intervention
   → 20% discount + free premium features
   → Contract lock-in incentives

🟡 MEDIUM RISK (30-70% churn probability)
   → Proactive email campaigns
   → Satisfaction surveys
   → Targeted promotions

🟢 LOW RISK (<30% churn probability)
   → Standard engagement
   → Loyalty rewards
   → Upsell opportunities
```

### 2. Retention Strategy Framework

**Month-to-Month Customers**:
- Offer discounts for 1-year/2-year contracts
- Highlight long-term cost savings
- Bundle services for better value

**New Customers (< 6 months)**:
- Enhanced onboarding experience
- Regular check-ins in first 3 months
- Early win-back campaigns

**High Monthly Charges**:
- Review pricing competitiveness
- Offer loyalty discounts
- Provide usage optimization tips

**Electronic Check Users**:
- Incentivize automatic payment methods
- Offer payment method switch bonuses

**No Tech Support/Online Security**:
- Promote value-added services
- Limited-time free trial periods
- Bundle discounts


## 📄 License

This project is for educational purposes. Dataset credit goes to Kaggle and original data providers.

---

## 🙏 Acknowledgments

- **Dataset**: Kaggle - Telco Customer Churn
- **Libraries**: Scikit-learn, XGBoost, Imbalanced-learn teams
- **Inspiration**: Real-world telecom churn prediction systems

---

## 📞 Contact & Support

If you have questions or suggestions:
- Open an issue on GitHub
- Reach out via email
- Star ⭐ this repository if you found it helpful!

---

## ⚡ Quick Start Guide

```bash
# 1. Clone/download this repository
# 2. Download dataset from Kaggle
# 3. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn xgboost imbalanced-learn jupyter

# 4. Run notebooks in order
jupyter notebook

# 5. Execute:
#    - 1_eda.ipynb
#    - 2_preprocessing.ipynb
#    - 3_model_comparison.ipynb
#    - 4_prediction.ipynb
#    - 5_hyperparameter_tuning.ipynb (optional)

# 6. Review results and deploy!
```

---

**Built with ❤️ by sudhir singh**

*Happy Learning! 🚀*
