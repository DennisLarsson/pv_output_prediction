# Photovoltaic output modeling and prediction using SciKit machine learning
## Summary
This project aims to develop a machine learning model for predicting solar panel output using historical data and global irradiance. The model is trained using simulated PVGIS (Photovoltaic Geographical Information System) data and optimized with various regressors and ensemble methods from SciKit-Learn and SciKit-Optimize. The best model, GradientBoostingRegressor, is then used to predict PV output for future data.

## Steps
```mermaid
flowchart LR
    A["Data Preparation"] --> B["Model Creation"]
    B --> C["Model Optimization"]
    C --> D["Model Evaluation"]
    D --> E["Prediction"]
    E --> F["Results"]
```
1. **Data Preparation:** Simulate hourly PVGIS data for 2022-2023, converting time and day of year into sine and cosine for cyclical features (`process_pvgis.py`).
2. **Model Creation:** Create multiple regressor models (LinearSVR, SGDRegressor, Ridge, etc.) and ensemble models (VotingRegressor, StackingRegressor) using SciKit-Learn and SciKit-Optimize (`optimize_model.py`).
3. **Model Optimization:** Use BayesSearchCV to find the best hyperparameters for each model and select the best estimator (`optimize_model.py`).
4. **Model Evaluation:** Evaluate the optimized models and select the best model based on their MAE scores (`optimize_model.py`).
5. **Prediction:** Use the trained model on the full data (2025) to predict PV output for future (2026) global irradiance data from SMHI, after data preparation of SMHI data (`predict_data.py` and `process_smhi.py`).
6. **Results:** The predicted output is stored in the 'predictions' folder and can be used for the AI Solar Battery Arbitrage project.

## Tools Used
- `SciKit-Learn` for model training and evaluation
- `SciKit-Optimize` for hyperparameter optimization
- `Jupyter Notebook` for data analysis and visualization
- `Python` for scripting and automation
- `NumPy` for numerical computations
- `Joblib` for saving and loading models

## Input data
### Training and testing
The input data for training is simulated hourly PVGIS data from https://re.jrc.ec.europa.eu/pvg_tools/en/#HR for 2022 
to 2023 with coordinates from outside of Stockholm, Sweden. The setup was a 1kW peak crystalline silicon cells with 
default 14% system loss and mounted with an slope of 42° and 0° azimuth.

The data contains time and date of year, PV output and G(i) (global irradiance). The time and day of year is converted 
to sine and cosine to better capture their cyclical nature.

The G(i) and sine and cosine time and day are used as training data and the PV output as used as labels.

### Predictions
Predictions of PV output were made using global irradiance data from SMHI https://strang.smhi.se/extraction/index.php. 
Data was collected from both January 1st 2025 to December 31st 2025 and from January 1st 2026 to May 31st 2026 and can 
be found in the folder 'data'.

## Model optimization
It optimizes several models from SciKit-Learn (see below) using SciKit-Optimize 'BayesSearchCV', including trying 
voting regressors and stacking regressors. The best model is then selected and saved to be used for predictions.

| Regressor models                                   | Negative MAE |
|----------------------------------------------------|--------------|
| LinearSVR (LSVR)                                         | -5.94        |
| SGDRegressor                                       | -6.42        |
| Ridge                                              | -6.49        |
| Lasso                                              | -6.28        |
| ElasticNet                                         | -6.49        |
| LinearRegression                                   | -6.50        |
| DecisionTreeRegressor                              | -2.58        |
| RandomForestRegressor (RFR)                              | -1.95        |
| ExtraTreesRegressor (ETR)                               | -1.76        |
| AdaBoostRegressor                                  | -8.11        |
| GradientBoostingRegressor (GBR)                         | -1.43        |
| __Ensemble models__                                | ---          |
| VotingRegressor (wo/ weights)                      | -3.96        |
| VotingRegressor (with weights)                     | -2.10        |
| StackingRegressor (LSVR, GBR, ETR, Lasso; FE*: RFR) | -1.63        |
| StackingRegressor (All optimized models; FE*: Ridge) | -1.55        |

*FE = Final Estimator

## Trained model
The script saves the scores and models of the best estimator for each model in a file 'model_results.joblib'. The file 
is too large to be included in this repo, but can be downloaded here: 
https://app.filen.io/#/d/15c92524-cab5-43c4-ab59-8a63c5388468%23zrDtf9kJoJIhzpAelUm3cCPKQhuRvi3g

The best model, GradientBoostingRegressor, have a mean cross-validation score of -1.43 W (Watts) negative mean absolute 
error (MAE). Given that the dataset has a range of values from 0 to 905.79 W, a mean of 118.32 W and a standard 
deviation of 212.28, a mean absolute error of around 1.43 W is 1.21% of the mean value and thus fairly accurate.

The choice of negative MAE as a score was chosen because the global irradiance dataset is right skewed (Skewness: 1.84), 
heavy-tailed (Kurtosis: 2.23) and has relatively many outliers (1.88% of samples), which MAE is more robust against.
See the outlier and errors analysis in the Jupyter Notebook in the folder 'data_analysis'.

This model is fitted to the full dataset and output as a .joblib file to be used for predictions for the AI 
Solar Battery Arbitrage project. The model is trained using a seed of 19475.

## Predictions
Training data (SMHI) in the form of global irradiance and sine and cosine time and day was used as input for the above fitted model to predict PV output for both the 2025 and 2026 dataset.

The results of this can be found in the folder 'predictions'.

The results of these files will be used for the 
[Solar Battery Arbitrage AI project](https://github.com/DennisLarsson/ai_solar_battery_arbitrage)
