# Robust Regression Engine

House price prediction (INR) that compares regularized linear models, tree-based models and Support Vector Regression, with several cross-validation strategies.

## Dataset
- 3,800 records, 12 original columns, no missing values
- Target: `house_price_inr`
- Features: area_sqft, bedrooms, bathrooms, location_score, property_age, distance_city_km, near_school, near_metro, crime_rate_index, sale_date (split into sale_year and sale_month)
- `property_id` is dropped before training

![Dataset preview](screenshots/01_dataset_preview.png)

## Workflow
1. Data understanding and preparation (80/20 train-test split, random_state=42, standard scaling)
2. Ridge and Lasso with alpha chosen by 5-fold CV
3. Cross-validation: K-Fold, Stratified K-Fold (price quintiles), LOOCV, Time Series Split
4. Decision Tree (unrestricted and controlled) and Random Forest
5. Linear SVR, RBF SVR and GridSearchCV tuning
6. Model comparison using MSE, MAE, RMSE and R2

## Results (test set)
| Model | Train RMSE | Test RMSE | Test MAE | R2 |
|---|---|---|---|---|
| Tuned RBF SVR | 2,117,488 | 2,242,249 | 1,637,712 | 0.9376 |
| Random Forest | 1,632,651 | 2,400,844 | 1,744,045 | 0.9284 |
| Original RBF SVR | 1,913,376 | 2,494,831 | 1,815,293 | 0.9227 |
| Lasso | 2,482,396 | 2,539,903 | 1,945,576 | 0.9199 |
| Ridge | 2,482,399 | 2,539,952 | 1,945,385 | 0.9199 |
| Linear SVR | 2,495,199 | 2,563,460 | 1,938,485 | 0.9184 |
| Decision Tree (controlled) | 1,983,854 | 2,812,470 | 2,065,624 | 0.9018 |

**Best model:** Tuned RBF SVR (C=10, gamma=0.01, epsilon=0.1).

## Key Findings
- Ridge (alpha=1) and Lasso (alpha=1000) perform almost identically; Lasso removed no features.
- area_sqft and location_score have the largest linear coefficients.
- Ridge scores are consistent across all four CV methods (RMSE about 2.49 million).
- The unrestricted Decision Tree overfits (train RMSE 0, test RMSE 3,290,412); limiting it lowers test RMSE to 2,812,470.

## Screenshots
### Ridge vs Lasso
![Ridge vs Lasso](screenshots/02_ridge_vs_lasso.png)
### Cross-validation
![Cross-validation](screenshots/03_cross_validation.png)
### Decision Tree vs Random Forest
![Tree models](screenshots/04_tree_models.png)
### SVR tuning
![SVR tuning](screenshots/05_svr_tuning.png)
### All models
![Model comparison](screenshots/06_model_comparison.png)
![Test RMSE](screenshots/07_rmse_chart.png)
![Train vs test](screenshots/08_train_vs_test.png)

## Tech Stack
Python, pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook

## How to Run
1. Install: `pip install pandas numpy matplotlib scikit-learn notebook`
2. Place the dataset in the same folder as the notebook, named exactly:
   `Advanced_Regression_HousePrice_Dataset_3800 - Advanced_Regression_HousePrice_Dataset_3800.csv.csv`
3. Run `jupyter notebook Robust_Regression_Engine.ipynb` and run all cells.

LOOCV fits one model per training row (3,040 fits), so that cell takes longer.

streamlit:https://robust-regression-engine-jpx6zwuntaxauswmphyanm.streamlit.app/

## Author
Subhash
