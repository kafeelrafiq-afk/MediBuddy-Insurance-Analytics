# MediBuddy Insurance Analytics – Capstone Project

## 1. Project Overview
This project analyses MediBuddy insurance data using Microsoft Power BI, Python and Machine Learning. The objective is to understand patterns in recorded insurance charges, identify important customer risk factors and develop a machine-learning model to predict insurance charges.

## 2. Dataset Description
Two Excel datasets were integrated using an Inner Join on the common column `Policy no.`.
- Total merged records: 1,338
- Numeric features: Age, BMI and Children
- Categorical features: Gender, Smoking Status and Region
- Target variable: `charges in INR`

## 3. Tools and Technologies
- Microsoft Power BI
- Python 3.13.7
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Jupyter Notebook
- Excel
- GitHub

## 4. Business Analysis
The project investigates eight business questions:
1. Does gender matter when extending insurance policies?
2. What is the average amount spent per policy?
3. Should policies differ based on geographic location?
4. Do dependents affect insurance charges?
5. Does BMI provide insights into insurance charges?
6. Is smoking status an important factor?
7. Does age influence insurance charges?
8. Can wellness incentives be considered based on BMI analysis?

## 5. Power BI Dashboard
The interactive dashboard includes Dashboard Overview, Risk Analysis, Gender Analysis, Business Insights, Business Recommendations, Key Findings, BMI Discount Analysis, Machine Learning Model Performance, Feature Importance, Actual vs Predicted Analysis, Overall Conclusion and Project Methodology. Interactive charts, KPI cards, slicers and filters are used to explore the data.

## 6. Exploratory Data Analysis (EDA)
A dedicated Jupyter Notebook, `MediBuddy_EDA_Analysis.ipynb`, was created to make exploratory analysis and visual findings visible.

The notebook includes eight visualisations:
1. Insurance Charges Distribution
2. Age Distribution
3. Smoking Impact on Insurance Charges
4. BMI Distribution
5. BMI vs Insurance Charges by Smoking Status
6. Average Insurance Charges by Gender
7. Average Insurance Charges by Region
8. Average Insurance Charges by Number of Children

### Key EDA Findings
- Insurance charges have a right-skewed distribution.
- Customer ages range approximately from 18 to 64.
- Smokers show substantially higher recorded insurance charges than non-smokers.
- BMI is concentrated mainly between 25 and 35.
- Smoking status and BMI together show useful patterns in charge variation.
- Average charges differ slightly by gender.
- Average charges vary across regions.
- Charges do not increase consistently with the number of children.

These findings describe associations in the dataset and do not establish causation.

## 7. Machine Learning Approach
Four regression models were evaluated:
1. Mean Baseline – DummyRegressor
2. Linear Regression
3. Random Forest Regressor
4. Tuned Random Forest Regressor

Model development included an 80/20 training and testing split, Scikit-learn preprocessing pipelines, a mean baseline model, GridSearchCV hyperparameter tuning, five-fold cross-validation, and evaluation using R², MAE and RMSE. GridSearchCV evaluated 108 hyperparameter combinations across five folds.

The Mean Baseline model uses the training target mean to generate predictions and provides a reference point for evaluating the machine-learning models.

## 8. Model Performance
Best-performing model: **Tuned Random Forest**

| Model | MAE (₹) | RMSE (₹) | R² |
|---|---:|---:|---:|
| Mean Baseline | 9,593.34 | 12,465.61 | -0.09% |
| Linear Regression | 4,181.19 | 5,796.28 | 78.36% |
| Random Forest | 2,534.46 | 4,598.33 | 86.38% |
| Tuned Random Forest | 2,487.92 | 4,349.61 | 87.81% |

The Tuned Random Forest achieved the best performance among the evaluated models, outperforming the baseline and other regression models.

## 9. Key Findings
- Smoking status has the strongest combined feature importance in the model.
- BMI and age also contribute to model predictions.
- Geographic regions show differences in average recorded insurance charges.
- Gender groups show relatively small differences in average charges.
- BMI analysis can help explore preventive healthcare and wellness initiatives.

Feature importance indicates predictive contribution, not cause and effect.

## 10. Reproducibility and Environment Setup
The project includes a pinned `requirements.txt` file to document the required Python package versions.

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

Run the machine-learning pipeline:
```bash
python medibuddy_ml_baseline_fixed.py
```

Open the EDA notebook:
```bash
python -m notebook
```
Then open `MediBuddy_EDA_Analysis.ipynb`. Keep both original Excel datasets in the same project folder as the Python script.

## 11. Project Deliverables
- Final Power BI dashboard (`.pbix`)
- Professional Python machine-learning script
- Baseline-enhanced model comparison (`.csv`)
- Cross-validation results (`.csv`)
- Grid search results (`.csv`)
- Predictions (`.csv`)
- Feature importance (`.csv`)
- EDA Jupyter Notebook (`.ipynb`)
- Environment dependencies (`requirements.txt`)
- Project documentation PDF

## 12. Conclusion
This project demonstrates how business intelligence, exploratory data analysis and machine learning can be combined to analyse insurance data and generate meaningful insights.

The Tuned Random Forest model achieved an R² score of 87.81% on the reported test evaluation. The baseline comparison provides additional evidence of model performance, while the EDA notebook makes the dataset's patterns and findings visible.

The findings represent associations within the available dataset and should not be interpreted as proof of causation. Model predictions are estimates, not guaranteed insurance charges.

---
**Project:** MediBuddy Insurance Analytics  
**Type:** Data Analytics and Machine Learning Capstone Project  
**Tools:** Power BI | Python | Scikit-learn | Jupyter Notebook | Excel
