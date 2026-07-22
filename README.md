# Polynomial Regression for Salary Prediction

## Objective
The objective of this project is to build and evaluate a Polynomial Regression model (Degree = 3) to predict employee salaries based on their position level. Since salary progression across job levels is non-linear—experiencing steep increases at upper-level positions—this project demonstrates how polynomial feature transformation captures non-linear trends better than standard linear regression.

---

## Dataset Link
* **Dataset Name:** Position Salaries Dataset
* **Source / URL:** [Kaggle - Position Salaries CSV](https://www.kaggle.com/datasets/devzery/position-salaries-csv)

---

## Libraries Used
* **Pandas:** Data loading, structure exploration, and summary statistics.
* **NumPy:** Numerical array manipulation and grid generation for plotting smooth curves.
* **Scikit-Learn:** 
  * `train_test_split` for dataset partitioning.
  * `PolynomialFeatures` for degree-3 feature transformation.
  * `LinearRegression` for model training.
  * `mean_absolute_error`, `mean_squared_error`, `r2_score` for model evaluation.
* **Matplotlib:** Visualization of original data points against the fitted polynomial curve.

---

## Methodology

### 1. Data Understanding & Preprocessing
* Loaded the dataset containing `Position`, `Level`, and `Salary`.
* Identified `Level` as the input feature ($X$) and `Salary` as the target variable ($y$).
* Verified zero missing values across all rows.
* Split data into **80% Training** and **20% Testing** subsets (`random_state=42`).

### 2. Feature Engineering & Model Training
* Transformed the single input feature ($X$) into polynomial features of degree 3 ($X, X^2, X^3$) using `PolynomialFeatures(degree=3)`.
* Fit a `LinearRegression` estimator on the poly-transformed training features.

### 3. Model Evaluation & Visualization
* Calculated MAE, MSE, and $R^2$ metrics on the hold-out test set.
* Plotted actual values against a smooth, high-resolution polynomial regression curve.

---

## Results

### Model Performance Metrics

| Evaluation Metric | Value |
| :--- | :--- |
| **Mean Absolute Error (MAE)** | $70,635.25 |
| **Mean Squared Error (MSE)** | $6,263,853,282.86 |
| **$R^2$ Score** | 0.8763 |

### Test Set: Predicted vs. Actual Salaries

| Position Level (Test Sample) | Actual Salary | Predicted Salary | Absolute Difference |
| :---: | :---: | :---: | :---: |
| **Level 8** | $500,000.00 | $606,335.60 | $106,335.60 |
| **Level 2** | $50,000.00 | $84,934.89 | $34,934.89 |

---

## Conclusion

* **Key Findings:** The dataset exhibits a strong non-linear relationship between position level and salary. Transforming the input feature to a 3rd-degree polynomial yielded an $R^2$ score of **0.8763**, indicating that the model accounts for approximately 87.6% of the variance in compensation.
* **Linear vs. Polynomial Regression:** Simple Linear Regression forces a straight-line fit ($y = \beta_0 + \beta_1 x$), which heavily underfits datasets with accelerating growth. Polynomial Regression introduces non-linear terms ($y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3$), allowing the model line to bend and conform to exponential curves.
* **Advantage for this Dataset:** Polynomial Regression effectively captures steep executive salary increases without compromising accuracy on lower-level compensation ranges.
