#!/bin/bash
set -e

python3 optimize_model.py -i tests/test_data_pv.csv -f tests/test_data_forecast.txt  -n 2 --seed 42 -v -T 1 -r model_results_test.joblib -o fitted_best_model_test.joblib

python3 predict_data.py tests/test_smhi.txt -m fitted_best_model_test.joblib -o predicted_pv_output_with_time_test.csv

diff tests/test_pred.csv predicted_pv_output_with_time_test.csv
