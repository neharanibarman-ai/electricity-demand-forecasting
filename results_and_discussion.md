# Results and Discussion

## 5.1 Experimental setup
The forecasting task uses a 168-hour historical lookback to predict the next 24 hours of electricity demand. The sequence data contains 47 input features. The chronological split contains 42,111 training sequences, 8,874 validation sequences, and 8,874 test sequences.

## 5.2 Overall model comparison
| Model | MAE | RMSE | MAPE | R² | Forecast Accuracy |
|---|---:|---:|---:|---:|---:|
| LSTM | 12.0949 | 18.1728 | 9.1864% | 0.8749 | 90.8136% |
| GRU | 12.3022 | 18.5233 | 9.1458% | 0.8701 | 90.8542% |
| Transformer V2 | 12.8375 | 18.9562 | 9.2413% | 0.8639 | 90.7587% |
| Transformer V1 | 41.5948 | 53.0794 | 28.0744% | -0.0670 | 71.9256% |

The LSTM achieved the lowest MAE and RMSE and the highest R² among the principal models. It is therefore selected as the final model. GRU achieved the lowest MAPE and a marginally higher derived forecast accuracy than LSTM, but the difference is very small.

## 5.3 LSTM performance
The LSTM obtained MAE 12.0949, RMSE 18.1728, MAPE 9.1864%, and R² 0.8749 on the test set. Its derived forecast accuracy was 90.8136%. The best recorded validation MAE was 0.04484 in scaled space at epoch 46.

These results indicate that the LSTM captured the major temporal patterns in the electricity-demand series effectively and provided the strongest overall balance of absolute error and explained variance.

## 5.4 GRU performance
The GRU produced MAE 12.3022, RMSE 18.5233, MAPE 9.1458%, and R² 0.8701. Its derived forecast accuracy was 90.8542%. The best validation MAE was 0.044801 in scaled space at epoch 47.

The GRU was very close to the LSTM, showing that both recurrent architectures were effective for this forecasting problem.

## 5.5 Transformer performance
Transformer V2 achieved MAE 12.8375, RMSE 18.9562, MAPE 9.2413%, and R² 0.8639. Its reported actual mean was 152.9264, predicted mean 147.8071, actual standard deviation 51.3849, predicted standard deviation 45.5151, and correlation 0.9361.

Transformer V1 performed poorly, with MAE 41.5948 and R² -0.0670. The V2 revision substantially improved the Transformer, but it still remained slightly behind the recurrent models.

## 5.6 Multi-horizon behavior
Transformer V2 horizon-wise MAE increased from approximately 7.8–8.4 during the earliest horizons to about 15–16 at later horizons, reaching 15.6430 at hour 24. This shows the expected increase in forecasting difficulty as the prediction horizon becomes longer.

Comparable original-scale horizon-wise results for all three principal models were not included in the supplied evaluation outputs, so the horizon analysis should be presented specifically as a Transformer V2 analysis rather than as a full model-to-model horizon comparison.

## 5.7 Discussion
The experiments show that recurrent architectures were particularly effective for this electricity-demand forecasting task. LSTM was the best overall model according to MAE, RMSE, and R², while GRU was nearly equivalent and slightly better on MAPE.

A major finding was the difference between Transformer V1 and V2. V1 produced highly collapsed predictions and poor generalization. V2 changed the temporal representation used for the final prediction and achieved a much lower validation error and substantially better test performance. This demonstrates that Transformer architecture choices are important for this dataset.

Overall, LSTM is selected for the final system because it provides the strongest overall test performance while remaining close to the GRU and clearly outperforming the first Transformer configuration.

## 5.8 Limitations and future work
The comparison is based on one chronological test split. Future work can evaluate multiple temporal splits, further tune the architectures, investigate additional attention mechanisms, and extend the system to probabilistic/quantile forecasting. The current comparison focuses on point-forecast metrics: MAE, RMSE, MAPE, and R².
