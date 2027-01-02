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
1. **Data Preparation:** Simulated hourly PVGIS data for 2022-2023, converting time and day of year into sine and cosine for cyclical features (`process_pvgis.py`). Transpose SMHI STRÅNG GHI to Plane of Array (PoA) data and calculate solar elevation and azimuth.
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
- `NumPy` and `Pandas` for numerical computations
- `pvlib` for transposing GHI to PoA and calculating solar elevation and azimuth
- `Joblib` for saving and loading models

## Input data
### Training and testing
The input data for training is simulated hourly PVGIS data from https://re.jrc.ec.europa.eu/pvg_tools/en/#HR for 2022 with coordinates from outside of Stockholm, Sweden. The setup was a 1kW peak crystalline silicon cells with default 14% system loss and mounted with an slope of 42° and 0° azimuth.

The data contains time and date of year, PV output and G(i) (global irradiance). The time and day of year is converted to sine and cosine to better capture their cyclical nature.

The solar radiation data G(i) from SMHI (https://strang.smhi.se/extraction/index.php), transposed to PoA, is used as training data, along solar elevation and sin and cos of azimuth, and the PV output from PVGIS as used as labels.

### Predictions
Predictions of PV output were made using global irradiance data from SMHI https://strang.smhi.se/extraction/index.php. 
Data was collected from both January 1st 2025 to December 31st 2025 and from January 1st 2026 to May 31st 2026 and can be found in the folder 'data'.

## Model optimization
It optimizes several models from SciKit-Learn (see below) using SciKit-Optimize 'BayesSearchCV', including trying 
voting regressors and stacking regressors. The best model is then selected and saved to be used for predictions.

For the fitted model, the bayes search was run over 50 iterations. data was trained on simulate PV out put data from January 1st 2022 to December 31st 2023.

| Regressor models                                   | Negative MAE |
|----------------------------------------------------------|---------------|
| LinearSVR (LSVR)                                         | -37.46        |
| SGDRegressor                                       | -44.29     |
| Ridge                                              | -44.66       |
| Lasso                                              | -43.54       |
| ElasticNet                                         | -44.65        |
| LinearRegression                                   | -43.45      |
| DecisionTreeRegressor                              | -35.46      |
| RandomForestRegressor (RFR)                              | -35.96       |
| ExtraTreesRegressor (ETR)                               | -35.98       |
| AdaBoostRegressor                                  | -40.49        |
| GradientBoostingRegressor (GBR)                         | -35.56        |
| __Ensemble models__                                | ---          |
| VotingRegressor (wo/ weights)                      | -38.68        |
| VotingRegressor (with weights)                     | -38.24        |
| StackingRegressor (LSVR, GBR, ETR, Lasso; FE*: RFR) | -36.49        |
| StackingRegressor (All optimized models; FE*: Ridge) | -37.71       |

*FE = Final Estimator

## Trained model
The script saves the scores and models of the best estimator for each model in a file 'model_results.joblib'. The file is too large to be included in this repo, but can be downloaded here: 
https://app.filen.io/#/d/15c92524-cab5-43c4-ab59-8a63c5388468%23zrDtf9kJoJIhzpAelUm3cCPKQhuRvi3g

The best model, GradientBoostingRegressor, have a mean cross-validation score of -33.60 negative mean absolute error (MAE). Given that the dataset has a range of values from 0 to 905.79 W, a mean of 115.72 W and a standard deviation of 210.90, a mean absolute error of 33.60 W (Watts) is 29% of the mean value.

The choice of negative MAE as a score was chosen because the global irradiance dataset is right skewed (Skewness: 1.89), heavy-tailed (Kurtosis: 2.40) and has relatively many outliers (2.1% of samples), which MAE is more robust against. 

See the outlier and errors analysis in the Jupyter Notebook in the folder 'data_analysis'.

This model is fitted to the full dataset and output as a .joblib file to be used for predictions for the AI 
Solar Battery Arbitrage project. The model is trained using a seed of 19475.

## Predictions
Training data (SMHI) in the form of global irradiance and sine and cosine time and day was used as input for the above fitted model to predict PV output for both the 2025 and 2026 dataset.

The results of this can be found in the folder 'predictions'.

The results of these files will be used for the 
[Solar Battery Arbitrage AI project](https://github.com/DennisLarsson/ai_solar_battery_arbitrage)
