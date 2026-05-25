# Stock Price Forecasting

This project introduces the creation of ML ensemble (Random forest) and Deep learning (Temporal CNN) models to predict extreme events in stock prices.

## Report

Our task is to explore different model architectures for time series forecasting.

We will start by comparing a deep learning model (temporal convolutional network) with an ML ensemble model (random forest) on predicting extreme events in the stock market.

In this report, we present an analysis of the procedures that we have followed and the results that we have concluded to.

1.  Random Forest

We performed a randomized search over the hyperparameters of the model and picked those that maximize the auc-roc of the validation set.

This model architecture tends to overfit a lot when dealing with our task. This is observed by the large difference between the aucroc of the train and test set, which is slightly above 0,15. The best model is achieved with max-depth=2 (which is relatively low), in an unsuccessful effort to mitigate overfitting.

The threshold selection has been picked by maximizing Youden’s J statistic (balancing false positives and negatives). This is not always the case, as it depends on business needs. 

Random Forest treats each row independently, meaning it does not capture time dependencies unless we enrich the feature engineering procedure.

The evaluation metrics are:

![Random forest metrics](images/rf.png)

When comparing with the random model, rf precision is very close to the event rate which is 0.2, but recall is way better. This indicates that the model lacks the precision required for directional trading but it serves as an effective risk management tool.

2.  TCNN

Firstly, in order to train our neural network we have scaled the dataset by subtracting each observation with the mean and dividing with the standard deviation of the dev set.

We performed a trail and error procedure to find the best hyperparameters of the tcnn model. Dropout, early stopping, and l2 reguralization were introduced to mitigate overfitting.

This model does not overfit. The difference between the aucroc of the train and test set is lower than 0,05.

The threshold selection has been picked by maximizing Youden’s J statistic (balancing false positives and negatives). We have also tested the maximizing f1 option which gives a better recall.

The evaluation metrics (maximizing Youden’s J statistic) are:

![Tcnn metrics 1](images/tcnn1.png)

The evaluation metrics (maximizing f1 score) are:

![Tcnn metrics 2](images/tcnn2.png)

When comparing with the random model, tcnn precision is 0.3, whereas event rate is 0.2 and recall has good results too. We therefore have an indication of a good all around model.

3.  Model comparison

* Both models possess an ability to identify extreme events (0.6 < aucroc < 0,7). TCNN performs better overall, in the view of aucroc, f1, accuracy on the test set and their respective differences with the train set. The rf model has a better recall with a great cost on precision. If our focus is to get a better recall, we can change the threshold accordingly. For example, if we pick the tcnn’s threshold by maximizing f1 we will achieve better recall.
* The best metric is aucroc because it is independent on the threshold selection and gives a good intuition of the predictive power of the model. Apart from aucroc, f1 is good metric that balances precision and recall.
* The dataset is not extremely imbalanced and the models handle class imbalance well.
* Several elements contribute to the difficulty of predicting stock prices such as:
    * Stock markets are sensible to political and economical decisions and events
    * Investor sentiment, influenced by news and market trends can cause sudden and hard to predict fluctuations.
    * Theory says that the efficient market reflects all available information, making it difficult to consistently outperform the market due to random and unexpected events.


## Scripts

1. Run data_processing.py to download and process the data. The dataset will be placed in a folder ./data .

2. Run random_forest.py to create the rf model. The model will be stored in a ./models folder.

3. Run temporal_cnn.py to create the tcnn model. The model will be stored in the ./models folder.

4. Run model_evaluation.py to produce evaluation reports for both models.

## Data

The dataset contains daily data for Apple stock, from "2015-01-01" to "2024-01-01". Running data_processing.py script will download it using yfinance.