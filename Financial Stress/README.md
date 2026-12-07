# Predicting Financial Stress Using Mobile Money Transaction Data

## Group Capstone Project

## 1. Project Overview

This project applies machine learning techniques to predict whether customers are likely to experience financial stress within the next 30 days using mobile money transaction history and other customer-related information.

Mobile money plays an important role in everyday financial activities across Africa, enabling households and small businesses to receive income, send money, pay bills, access services, and manage daily expenses.

By analysing six months of mobile money transaction history, customer demographics, financial activities, and account balance patterns, this project aims to identify early warning signs of financial hardship and develop a predictive model that estimates customers' likelihood of experiencing liquidity stress.

The project covers data exploration, preprocessing, model development, evaluation, hyperparameter tuning, and prediction on a separate test dataset.

## 2. Project Problem Statement

Mobile money is central to everyday financial life across Africa. It helps millions of households and small businesses receive income, send money, pay bills, access services, and manage day-to-day expenses.

However, when financial pressure begins to build, customers often show early warning signs in their transaction behaviour before any formal default occurs. Detecting these signals early can help financial institutions provide timely support and reduce the risk of deeper financial hardship.

This project addresses the challenge of identifying customers who are likely to experience financial stress within the next 30 days using six months of mobile money transaction history.

The goal is to build a machine learning model that analyses customers' transaction behaviour and other relevant information to predict potential financial stress before it develops into deeper financial hardship.

## 3. Project Contributors

### Project Lead

**Adedokun Elizabeth Adenike**

Email: adedokunelizabeth32@gmail.com

### Collaborators

1. **Okoro Isaac Chisom**

   Email: isaacchisom95@gmail.com

2. **Paul Victor Eshiokhe**

   Email: israelvictor5@gmail.com

## 4. Project Objectives

- Explore mobile money transaction data and customer-related information.
- Perform Exploratory Data Analysis (EDA) to identify patterns and relationships.
- Examine customer demographics, transaction activities, and financial behaviour.
- Identify potential early warning signs of financial stress.
- Clean and preprocess the dataset for machine learning.
- Develop and evaluate different classification models.
- Compare model performance and select the most suitable model.
- Apply hyperparameter tuning to improve model performance.
- Generate predicted financial stress probabilities for the test dataset.

## 5. Dataset Description

The dataset contains customer demographic information, geographical details, mobile money transaction activities, account balance information, and earning patterns.

The project uses six months of mobile money transaction history to predict customers' likelihood of experiencing financial stress within the next 30 days.

### Dataset Size

| Dataset | Number of Records | Number of Columns |
|---|---:|---:|
| Training Dataset | 40,000 | 184 |
| Test Dataset | 30,000 | 183 |

The training dataset contains 184 columns, including the customer ID and target variable, while the test dataset contains 183 columns, including the customer ID.

After removing the ID and target variable, 182 input features were used for model development.

### Target Variable

`liquidity_stress_next_30d`

- `1` – Customer is expected to experience liquidity stress within the next 30 days.
- `0` – Customer is not expected to experience liquidity stress within the next 30 days.

### Target Variable Distribution

| Class | Description | Number of Customers | Percentage |
|---|---|---:|---:|
| 0 | No liquidity stress | 34,000 | 85% |
| 1 | Liquidity stress | 6,000 | 15% |
| **Total** | | **40,000** | **100%** |

The target variable distribution indicates an imbalanced dataset, with a higher proportion of customers classified as not experiencing liquidity stress.

### Features Used

The dataset contains 182 input features covering different aspects of customer information and financial activities, including:

- Customer age.
- Gender.
- Geographical region.
- Smartphone ownership.
- Customer segment.
- Earning pattern.
- Average Revenue Per User (ARPU).
- Customer activity rate.
- Monthly Paybill transaction volume and total value.
- Monthly Merchant Pay transaction activities.
- Monthly bank transfer activities.
- Mobile money sent transactions.
- Money received transactions.
- Account balance information.
- Other mobile money transaction-related features.

## 6. Tools and Technologies

The following tools and libraries were used throughout the project:

| Tool / Library | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Data analysis and model development environment |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | Data preprocessing, model development, and evaluation |
| Joblib | Saving trained models and preprocessing objects |

## 7. Project Workflow

### 7.1 Data Loading and Initial Inspection

Loaded the training and test datasets using Pandas.

Initial inspection was performed to understand:

- Dataset dimensions.
- Column names.
- Data types.
- Statistical summaries.
- Missing values.
- Duplicate records.

The training dataset contained 40,000 records and 184 columns.

### 7.2 Data Understanding

Reviewed the dataset features, target variable, class distribution, and overall data quality.

The analysis identified:

- No missing values in the training dataset.
- No duplicate records.
- No constant numerical features.
- No numerical feature pairs with an absolute correlation above 0.95.

The target variable was also examined to understand the distribution of customers experiencing and not experiencing liquidity stress.

### 7.3 Exploratory Data Analysis (EDA)

Performed statistical and visual analysis to investigate the distribution of variables and relationships between customer characteristics and financial stress.

The analysis covered:

**Categorical Feature Analysis**

- Distribution of customers by gender.
- Distribution of customers by geographical region.
- Smartphone ownership.
- Customer segments.
- Customer earning patterns.

**Numerical Feature Analysis**

- Customer age distribution.
- Average Revenue Per User (ARPU).
- Monthly average daily account balances.
- Monthly Paybill transaction volumes.
- Monthly Paybill transaction total values.
- Monthly highest Paybill transaction amounts.
- Monthly Merchant Pay transaction activities.
- Bank transfer activities.
- Mobile money sent transactions.
- Money received transactions.
- Correlation analysis.

Visualizations were created using Matplotlib and Seaborn to understand customer characteristics and transaction patterns.

### 7.4 Data Preprocessing

The following preprocessing activities were performed:

- Identified numerical and categorical features.
- Examined missing values and duplicate records.
- Checked for constant numerical features.
- Performed correlation analysis.
- Removed the customer ID column from the modelling features.
- Separated input features and target variable.
- Split the dataset into training and validation sets using an 80:20 ratio.
- Applied stratified sampling to maintain the original target distribution.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.

The training dataset contained:

- 177 numerical features.
- 5 categorical features.

Scikit-learn pipelines and preprocessing tools were used to prepare the data for model development.

### 7.5 Model Development

Developed and evaluated the following classification algorithms:

1. Logistic Regression
2. Random Forest Classifier
3. Extra Trees Classifier
4. Gradient Boosting Classifier

The models were implemented using Scikit-learn pipelines to combine preprocessing and model training.

### 7.6 Model Evaluation

The models were evaluated using two main performance metrics:

**Log Loss**

Measures how accurately the model predicts probabilities by comparing predicted probabilities with actual outcomes. Lower Log Loss values indicate better performance.

**ROC-AUC**

Measures the model's ability to distinguish between customers who are likely to experience financial stress and those who are not. Higher ROC-AUC values indicate better classification performance.

### 7.7 Cross-Validation

Applied 5-fold Stratified Cross-Validation to the Gradient Boosting model to assess its consistency and performance across different data splits.

The model achieved:

- Mean Cross-Validation Log Loss: 0.3322
- Mean Cross-Validation ROC-AUC: 0.8336

The results indicated relatively consistent performance across the five validation folds.

### 7.8 Hyperparameter Tuning

Applied RandomizedSearchCV to optimize the Gradient Boosting model.

The tuning process explored different combinations of:

- Number of estimators.
- Learning rate.
- Maximum tree depth.
- Minimum samples split.
- Minimum samples leaf.

The best hyperparameters obtained were:

| Parameter | Best Value |
|---|---:|
| Number of Estimators | 200 |
| Learning Rate | 0.05 |
| Maximum Depth | 5 |
| Minimum Samples Split | 5 |
| Minimum Samples Leaf | 2 |

The tuned model achieved a best cross-validation Log Loss of 0.3044.

### 7.9 Final Model Selection

Compared the performance of the four classification algorithms and the tuned Gradient Boosting model.

The Tuned Gradient Boosting model was selected based on its overall validation performance, achieving the lowest Log Loss and highest ROC-AUC among the evaluated models.

### 7.10 Test Dataset Prediction

Applied the selected Tuned Gradient Boosting model to the separate test dataset containing 30,000 customer records.

The model generated probability predictions representing the likelihood of each customer experiencing liquidity stress within the next 30 days.

The predictions were saved in a CSV file named:

`submission.csv`

## 8. Model Performance Comparison

The models were evaluated using Log Loss and ROC-AUC.

| Model | Log Loss | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.3777 | 0.7507 |
| Random Forest | 0.3540 | 0.7795 |
| Extra Trees | 0.3782 | 0.7346 |
| Gradient Boosting | 0.3424 | 0.8174 |
| **Tuned Gradient Boosting** | **0.3108** | **0.8535** |

The results show that Tuned Gradient Boosting achieved the best validation performance among the five model configurations.

## 9. Evaluation Criteria

The original project challenge uses a multi-metric evaluation approach based on two error and classification performance metrics.

The final leaderboard score uses the following weighted evaluation:

| Evaluation Metric | Weight | Description |
|---|---:|---|
| Log Loss | 60% | Measures how well predicted probabilities match actual outcomes and penalizes confident incorrect predictions. |
| ROC-AUC | 40% | Measures how well the model ranks financially stressed customers above non-stressed customers. |

**Total Evaluation Weight: 100%**

Log Loss carries a higher weight in the evaluation, making accurate probability predictions particularly important.

The project therefore focused on improving both probability estimation and the model's ability to distinguish between the two classes.

## 10. Selected Model

**Tuned Gradient Boosting**

The Tuned Gradient Boosting model was selected based on its overall validation performance.

Its validation results were:

- Log Loss: 0.3108
- ROC-AUC: 0.8535

It achieved the lowest Log Loss and highest ROC-AUC among all five model configurations evaluated.

The tuned model also improved upon the original Gradient Boosting model:

| Metric | Original Gradient Boosting | Tuned Gradient Boosting |
|---|---:|---:|
| Log Loss | 0.3424 | 0.3108 |
| ROC-AUC | 0.8174 | 0.8535 |

The improvement in both metrics indicates that hyperparameter tuning enhanced the model's probability predictions and its ability to distinguish between customers experiencing and not experiencing liquidity stress.

## 11. Test Dataset Predictions

The selected Tuned Gradient Boosting model was applied to the separate test dataset containing 30,000 customer records.

The model generated probability predictions rather than direct binary class labels.

### Prediction Summary

| Metric | Value |
|---|---:|
| Total Predictions | 30,000 |
| Average Predicted Probability | 14.77% |
| Minimum Predicted Probability | 0.88% |
| Maximum Predicted Probability | 95.65% |
| Median Predicted Probability | 9.11% |

The predicted probabilities varied across customers, indicating different estimated levels of financial stress risk.

Most customers received relatively low predicted probabilities, while a smaller proportion received higher predicted probabilities.

### Prediction Output

The generated predictions were saved in:

`submission.csv`

The submission file contains:

- `ID`
- `liquidity_stress_next_30d`

The second column contains the predicted probability of a customer experiencing liquidity stress within the next 30 days.

All 30,000 test records received predictions, and no missing values were recorded in the submission file.

## 12. Key Findings and Project Outcomes

The Exploratory Data Analysis revealed several patterns within the customer dataset.

### Customer Demographics

- Female customers account for 23,908 observations (59.77%).
- Male customers account for 16,092 observations (40.23%).
- Coastal & Eastern Corridor has the highest customer population, with 8,776 customers.
- Islander has the lowest customer population, with 2,584 customers.
- Customers with smartphones account for 54.89% of the dataset.
- MVC represents the largest customer segment, accounting for 51.33%.
- Weekly earners represent the largest earning group, accounting for approximately 60.29%.

### Numerical Feature Analysis

- The average customer age is approximately 44.2 years.
- Customer ages range from 18 to 70 years.
- ARPU has a positively skewed distribution, with a mean higher than its median.
- Monthly average daily account balances show relatively similar distributions across the six months.
- Paybill transaction volumes and values show considerable variation, with many customers recording low or zero transaction activity and a smaller group recording higher values.

### Model Development Outcomes

The project successfully developed and evaluated four classification algorithms, including an additional tuned Gradient Boosting model.

The Tuned Gradient Boosting model emerged as the best-performing model, achieving:

- Validation Log Loss: 0.3108
- Validation ROC-AUC: 0.8535

The project also produced:

- A trained machine learning model.
- A saved preprocessing object.
- Exploratory data analysis visualizations.
- Predicted probabilities for 30,000 test records.
- A submission CSV file.

## 13. Recommendations and Future Improvements

- Explore additional customer and transaction-related features that may contribute to financial stress.
- Investigate techniques for handling class imbalance and assess their effect on model performance.
- Explore additional classification algorithms and hyperparameter tuning techniques.
- Conduct further validation using actual future customer outcomes.
- Investigate feature importance to better understand the factors influencing financial stress predictions.
- Monitor model performance over time to identify possible changes in customer transaction patterns.
- Explore how financial institutions can use early warning signals to provide timely support to customers who may be experiencing financial hardship.

## 14. Project Files

The project includes the following files and folders:

| File / Folder | Description |
|---|---|
| `Financial Stress.ipynb` | Contains the complete data analysis, preprocessing, model development, evaluation, and prediction workflow. |
| `Visualizations/` | Contains charts generated during Exploratory Data Analysis and model prediction analysis. |
| `Financial_Stress_Prediction_Model.pkl` | Saved trained machine learning model. |
| `Financial_Stress_Prediction_Preprocessor.pkl` | Saved preprocessing object. |
| `submission.csv` | Contains predicted financial stress probabilities for the 30,000 test records. |
| `README.md` | Provides an overview of the project, methodology, evaluation, findings, and outcomes. |

## 15. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/Financial-Stress-Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Financial-Stress-Prediction
```

### Step 3: Install the Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

### Step 4: Prepare the Dataset

Ensure the training and test datasets are available in the locations specified in the notebook.

The required dataset files are:

- `Train(1).csv`
- `Test.csv`

### Step 5: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 6: Run the Notebook

Open `Financial Stress.ipynb` and execute the notebook cells sequentially to reproduce the data analysis, preprocessing, model development, evaluation, and prediction process.

## 16. Conclusion

This project demonstrated the application of machine learning techniques to predict potential liquidity stress among customers using mobile money transaction history and other customer-related information.

Through Exploratory Data Analysis, data preprocessing, model development, and evaluation, four classification algorithms were developed and compared. Hyperparameter tuning was also applied to the Gradient Boosting model to improve its performance.

The Tuned Gradient Boosting model was identified as the best-performing model, achieving a validation Log Loss of 0.3108 and ROC-AUC of 0.8535.

The selected model was subsequently trained using the full training dataset and used to generate predicted probabilities for the 30,000 records in the test dataset. The predictions were saved in a submission file named `submission.csv`.

Overall, the project demonstrates how mobile money transaction data can be used to identify potential early warning signs of financial stress and estimate customers' likelihood of experiencing liquidity challenges.

The findings highlight the potential of machine learning to support financial institutions in identifying customers who may be at risk and providing timely support before financial hardship becomes more severe.

## 17. Disclaimer

This project is intended for educational and research purposes. The predictions generated by the model represent estimated probabilities and should not be treated as definitive financial conclusions or used as the sole basis for financial decisions.

Further validation against actual future customer outcomes is required before any real-world application.

**Target Prediction:** Customer Liquidity Stress Within the Next 30 Days
