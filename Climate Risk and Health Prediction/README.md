# Climate-Sensitive Mortality Prediction Using Demographic, Geographic, and Climate Data

## Project Overview

This project applies machine learning techniques to predict whether a recorded mortality case is climate-sensitive using demographic, geographical, and climate-related features.

The project involves data exploration, preprocessing, model development, evaluation, and prediction on a separate test dataset to identify patterns and build a classification model.

## Project Contributors

### Project Lead

**Adedokun Elizabeth Adenike**  
Email: adedokunelizabeth32@gmail.com

### Collaborators

1. **Okoro Isaac Chisom**  
   Email: isaacchisom95@gmail.com

2. **Paul Victor Eshiokhe**  
   Email: israelvictor5@gmail.com

## Project Objectives

- Explore demographic, geographical, and climate-related data.
- Perform Exploratory Data Analysis (EDA) to identify patterns and relationships.
- Clean and preprocess the dataset for machine learning.
- Develop and evaluate different classification models.
- Compare model performance and select the most suitable model.
- Generate predictions using the selected model.

## Dataset Description

The dataset contains demographic, geographical, and climate-related information.

**Target Variable:** `is_climate_sensitive`

- `1` – Climate-sensitive
- `0` – Non-climate-sensitive

**Features Used:**

- Age
- Gender
- Zone
- Average temperature
- Maximum temperature
- Minimum temperature
- Precipitation
- Latitude
- Longitude
- Year
- Month

The training dataset contains 3,146 records, while the test dataset contains 1,030 records.

## Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Workflow

### 1. Data Loading and Initial Inspection

Loaded the training and test datasets and examined their structure, dimensions, data types, and contents.

### 2. Data Understanding

Reviewed the dataset features, target variable, class distribution, and overall data quality. The training dataset contained no missing values or duplicate records.

### 3. Exploratory Data Analysis (EDA)

Performed statistical and visual analysis to investigate the distribution of variables and relationships between demographic, geographical, and climate-related features and climate sensitivity.

### 4. Data Preprocessing

- Extracted year and month from the death date.
- Removed unnecessary columns.
- Separated the features and target variable.
- Split the training data into training and validation sets.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.

### 5. Model Development

Developed the following classification models:

- Logistic Regression
- Random Forest Classifier
- Extra Trees Classifier

### 6. Hyperparameter Tuning

Applied GridSearchCV to tune the Logistic Regression model and identify suitable hyperparameters.

### 7. Model Evaluation and Comparison

Evaluated the models using Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Log Loss.

### 8. Final Model Selection

Compared the performance of the four model versions and selected the original Logistic Regression model based on its overall validation performance.

### 9. Test Dataset Prediction

Applied the selected model to the separate test dataset and generated predictions for all 1,030 records.

## Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Log Loss |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7603 | 0.7692 | 0.9024 | 0.8305 | 0.8223 | 0.4952 |
| Random Forest | 0.7317 | 0.7625 | 0.8537 | 0.8055 | 0.7985 | 0.5118 |
| Extra Trees | 0.7048 | 0.7424 | 0.8366 | 0.7867 | 0.7595 | 0.5535 |
| Tuned Logistic Regression | 0.7524 | 0.7592 | 0.9073 | 0.8267 | 0.8248 | 0.5069 |

## Selected Model

**Logistic Regression**

The original Logistic Regression model was selected based on its overall performance across the evaluation metrics.

Its validation results were:

- Accuracy: 76.03%
- Precision: 76.92%
- Recall: 90.24%
- F1-Score: 83.05%
- ROC-AUC: 82.23%
- Log Loss: 0.4952

It achieved the highest accuracy, precision, and F1-score, as well as the lowest Log Loss among the four model versions evaluated. Although Tuned Logistic Regression achieved slightly higher recall and ROC-AUC, the original model demonstrated stronger overall performance across the selected metrics.

## Test Dataset Predictions

The selected Logistic Regression model was applied to the separate test dataset containing 1,030 records.

**Prediction Distribution:**

| Class | Prediction | Number of Records | Percentage |
|---|---|---:|---:|
| 0 | Non-climate-sensitive | 229 | 22.23% |
| 1 | Climate-sensitive | 801 | 77.77% |
| **Total** | | **1,030** | **100%** |

The generated predictions were saved in:

`Climate_Sensitive_Mortality_Predictions.csv`

## Key Findings and Project Outcomes

The Exploratory Data Analysis revealed that age had a noticeable relationship with climate sensitivity. The median age for climate-sensitive cases was approximately 1 year, compared with approximately 46 years for non-climate-sensitive cases. Age also recorded a negative correlation with the target variable, while temperature and precipitation showed relatively weak correlations.

The project successfully developed and evaluated three classification algorithms, including an additional tuned Logistic Regression version. The original Logistic Regression model was selected based on its overall validation performance.

The project also produced a trained model, a saved preprocessing object, visualizations, and a CSV file containing predictions for the 1,030 test records.

## Recommendations and Future Improvements

- Explore additional demographic, geographical, and environmental variables that may contribute to climate-sensitive mortality.
- Use larger and more diverse datasets to improve model development and generalisation.
- Investigate additional classification algorithms and hyperparameter tuning techniques.
- Conduct further validation using appropriate real-world data before considering practical applications.

## Project Files

The project includes:

- **Jupyter Notebook:** Contains the complete data analysis, preprocessing, model development, evaluation, and prediction workflow.
- **Visualizations/**: Contains charts generated during Exploratory Data Analysis.
- **Climate_Sensitive_Mortality_Model.pkl:** Saved Logistic Regression model.
- **Climate_Sensitive_Mortality_Preprocessor.pkl:** Saved preprocessing object.
- **Climate_Sensitive_Mortality_Predictions.csv:** Generated predictions for the test dataset.

## How to Run the Project

1. Clone or download the project repository.
2. Install the required Python libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn joblib
   ```

3. Open the Jupyter Notebook.
4. Ensure the training and test datasets are available in the locations specified in the notebook.
5. Run the notebook cells sequentially to reproduce the analysis, model development, evaluation, and predictions.

## Conclusion

This project demonstrated the application of machine learning techniques to climate-sensitive mortality prediction using demographic, geographical, and climate-related data.

Through data exploration, preprocessing, model development, and evaluation, Logistic Regression was identified as the most suitable model among those tested based on its overall validation performance.

The project provided an opportunity to apply data science techniques to a public health-related problem and demonstrated how machine learning can support further research into patterns associated with climate-sensitive mortality.

## Disclaimer

This project is intended for educational and research purposes. Its predictions should not be treated as definitive medical or public health conclusions. Further validation is required before any real-world application.
