import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, PredefinedSplit
import joblib
import os

from src.data_processing import *


def build_model(
    X_dev,
    y_dev,
    split_index,
    n_iter=100,
    scoring='auc_roc',
    return_train_score=False,
    verbose=0
    ):
    """ 
    Builds and trains the model.

    Arguments:
        X_dev -- features dataset
        y_dev -- target variable
        split_index -- array pointing the indexes of train (-1 value) and val (0 value)
    
    Returns:
        classifier -- the best model fitted.
    """


    classifier = RandomForestClassifier(
        n_jobs=-1,
        random_state=0
    )

    param_grid = {
        'n_estimators': [500,800,1000,1500],
        'max_depth': np.arange(1,10,1),
        'min_samples_split': [5,10,20,30],
        'min_samples_leaf': [2,5,7,10],
        'max_features': [0.6,0.7,0.8],
        'max_samples': [0.8,0.9,1.0]
    }

    ps = PredefinedSplit(test_fold = split_index)

    grid_search = RandomizedSearchCV(
        estimator=classifier,
        n_iter=n_iter,
        param_distributions=param_grid,
        scoring=scoring,
        cv=ps,
        n_jobs=-1,
        random_state=0,
        return_train_score=return_train_score,
        verbose=verbose,
        refit=False
    )

    grid_search.fit(X_dev, y_dev)

    best_params = grid_search.best_params_
    classifier.set_params(**best_params)

    _X_train = X_dev.loc[np.array(split_index)==-1]
    _y_train = y_dev.loc[_X_train.index]

    classifier.fit(_X_train, _y_train)

    return classifier


if __name__=='__main__':

    df = load_data("AAPLUSD","./data/")

    train, val, test = split_dataset(df)

    train_rf = feature_engineering_rf(train)
    val_rf = feature_engineering_rf(val)
    test_rf = feature_engineering_rf(test)

    datasets = prepare_datasets_rf(train_rf, val_rf, test_rf)

    classifier = build_model(
        datasets["X_dev"],
        datasets["y_dev"],
        split_index=[-1 if i in datasets["X_train"].index else 0 for i in datasets["X_dev"].index],
        n_iter=100,
        scoring='roc_auc',
        return_train_score=True,
        verbose=10
        )

    if not os.path.exists('./models/'):
        os.makedirs('./models/')
    
    joblib.dump(classifier, "./models/rf.joblib")
