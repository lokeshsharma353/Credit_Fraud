# Fraud Detection System - Imbalanced Classification

A machine learning project demonstrating fraud detection using imbalanced classification techniques on the Kaggle Credit Card Fraud Detection dataset.

## 🎯 Project Overview

This project tackles the challenge of detecting fraudulent credit card transactions in a highly imbalanced dataset where only 0.17% of transactions are fraudulent. The focus is on maximizing fraud detection (recall) while maintaining acceptable precision.

## 📊 Dataset

- **Source**: [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- **Size**: 284,807 transactions
- **Features**: 30 (28 PCA-transformed + Time + Amount)
- **Target**: Binary classification (0: Normal, 1: Fraud)
- **Imbalance**: 99.83% normal vs 0.17% fraud

## 🔧 Technical Approach

### 1. Data Preprocessing
- Feature scaling for Time and Amount
- Exploratory data analysis
- Class distribution analysis

### 2. Imbalanced Classification Techniques
- **SMOTE** (Synthetic Minority Oversampling Technique)
- **Class weighting** in algorithms
- **Stratified sampling** for train-test split

### 3. Model Selection
- Logistic Regression with class balancing
- Random Forest with class weighting
- XGBoost with scale_pos_weight

### 4. Evaluation Strategy
- **Primary Metric**: F1-Score (balance of precision and recall)
- **Secondary Metrics**: ROC-AUC, Precision, Recall
- **Business Metrics**: False positive rate, cost analysis
- **Validation**: 5-fold stratified cross-validation

### 5. Threshold Optimization
- Custom threshold tuning for business requirements
- Precision-recall tradeoff analysis

## 📈 Key Results

- **Best Model**: XGBoost with optimized threshold
- **F1-Score**: ~0.85+ (varies with threshold)
- **Recall**: 85%+ fraud detection rate
- **Precision**: Balanced to minimize false alarms
- **ROC-AUC**: 0.95+ across all models

## 🛠️ Installation & Usage

1. **Clone the repository**
```bash
git clone <repository-url>
cd Fraud_Detector
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Download dataset**
- Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- Place it in the project root directory

4. **Run the notebook**
```bash
jupyter notebook fraud_detection_system.ipynb
```

## 💼 Business Impact

- **High Detection Rate**: Catches 85%+ of fraudulent transactions
- **Low False Alarms**: <1% false positive rate
- **Cost Optimization**: Minimizes investigation costs
- **Scalable Solution**: Ready for real-time deployment

## 🎓 Skills Demonstrated

### Machine Learning
- Imbalanced classification techniques
- Model selection and comparison
- Hyperparameter optimization
- Cross-validation strategies

### Data Science
- Exploratory data analysis
- Feature engineering
- Statistical analysis
- Data visualization

### Business Acumen
- Cost-benefit analysis
- Threshold optimization
- Performance metrics interpretation
- Stakeholder communication

## 📁 Project Structure

```
Fraud_Detector/
├── fraud_detection_system.ipynb    # Main notebook
├── requirements.txt                # Dependencies
├── README.md                      # Project documentation
└── creditcard.csv                 # Dataset (download separately)
```

## 🔍 Key Features

1. **Comprehensive EDA** with class distribution analysis
2. **Multiple resampling techniques** comparison
3. **Algorithm comparison** with proper evaluation
4. **Threshold optimization** for business needs
5. **Feature importance** analysis
6. **Business impact** quantification

## 📊 Visualizations

- Class distribution before/after SMOTE
- ROC curves and Precision-Recall curves
- Confusion matrices
- Feature importance plots
- Threshold optimization analysis
- Model performance comparison

## 🚀 Future Enhancements

- Real-time scoring API
- Advanced ensemble methods
- Deep learning approaches
- Anomaly detection techniques
- Model monitoring and drift detection

---

**Note**: This project is designed for educational and portfolio purposes, demonstrating proficiency in handling imbalanced classification problems in machine learning.