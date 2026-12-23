
# Breast Cancer Classification Using Machine Learning

An end-to-end machine learning project that explores breast cancer diagnostic classification using numerical cell-nucleus measurements from the Wisconsin Diagnostic Breast Cancer dataset.

## Project Overview

This project aims to classify samples into two categories:

- Benign (B)
- Malignant (M)

It includes exploratory data analysis, preprocessing, model comparison, hyperparameter tuning, evaluation and an interactive Streamlit application.

## Dataset

- Total samples: 569
- Numerical features: 30
- Benign samples: 357
- Malignant samples: 212
- Target column: diagnosis

The dataset contains measurements derived from cell nuclei in fine-needle aspirate images.

## Machine Learning Workflow

1. Dataset inspection and quality audit
2. Exploratory Data Analysis
3. Feature-target separation
4. Stratified train-test split
5. Model training and comparison
6. Hyperparameter tuning
7. Model evaluation
8. Saving the trained model
9. Interactive prediction application

## Algorithms Compared

- Logistic Regression
- Ridge Classifier
- Linear Discriminant Analysis
- Quadratic Discriminant Analysis
- K-Nearest Neighbours
- Linear SVM
- RBF SVM
- Decision Tree
- Random Forest
- Extra Trees
- AdaBoost
- Gradient Boosting
- Histogram Gradient Boosting
- Gaussian Naive Bayes
- MLP Neural Network

## Evaluation Metrics

Models were evaluated using:

- Accuracy
- Precision
- Malignant Recall
- F1-score
- Specificity
- ROC-AUC
- Confusion Matrix

## Interactive Application

The Streamlit application supports:

- Manual entry of 30 numerical measurements
- CSV-based batch predictions
- Benign and malignant probability estimates
- Downloading prediction results

## Project Structure

```text
breast_cancer/
├── data/
│   └── raw/
├── models/
│   └── breast_cancer_model.pkl
├── reports/
├── src/
├── 01_dataset_understanding.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/yashikasacher/breast-cancer-ml-research.git
cd breast-cancer-ml-research
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the original dataset at:

```text
data/raw/breast-cancer.csv
```

Run the application:

```bash
streamlit run app.py
```

## Important Limitations

This project is intended for educational and research-learning purposes only.

It is not a clinically validated diagnostic system and must not be used for medical decisions.

The dataset is relatively small and historical. Results on this dataset do not establish performance on new patient populations.

The test set was inspected during initial baseline evaluation, so final results should be interpreted with this model-selection limitation in mind.

## Future Improvements

- SHAP-based model explainability
- Feature selection experiments
- Improved validation and calibration
- External dataset evaluation
- Application interface improvements

## Author

Yashika Sacher

GitHub: https://github.com/yashikasacher
