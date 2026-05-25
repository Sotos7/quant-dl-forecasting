import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, \
                            f1_score, accuracy_score, confusion_matrix, roc_auc_score, roc_curve

from src.data_processing import *
from src.random_forest import *
from src.temporal_cnn import *


def choose_threshold(model, model_type, X, y, plot=False):
    """ 
    Pick a threshold for the classifier.

    Arguments:
        model -- the classifier
        model_type -- 'rf' for random forest model or 'tcnn' for tcnn model
        X -- X dataset for the selection process
        y -- y dataset for the selection process
        plot -- whether to show the precision recall plot of not

    Returns:
        threshold -- the threshold of the classifier.
    """
    if model_type == "rf":
        y_proba = model.predict_proba(X)[:,1]
    elif model_type == "tcnn":
        y_proba = model(X)
        y_proba = y_proba.detach().numpy().reshape(-1,)
        y = y.numpy().reshape(-1,)
    else:
        raise ValueError("model_type values should be 'rf' ot 'tcnn'.")

    precision, recall, thresholds = precision_recall_curve(y, y_proba)
    
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where = precision + recall > 0)

    fpr, tpr, auc_roc_thresholds = roc_curve(y, y_proba)
    J_statistic = auc_roc_thresholds[np.argmax(tpr - fpr)]

    if plot == True:
        import plotly.graph_objects as go

        fig = go.Figure()

        fig.add_trace(go.Scatter(x=thresholds, y=precision[:-1], name="Precision"))
        fig.add_trace(go.Scatter(x=thresholds, y=recall[:-1], name="Recall"))
        fig.add_trace(go.Scatter(x=thresholds, y=f1[:-1], name="F1-score"))

        fig.update_layout(
            height=400, 
            # width=1200,
            title="Threshold selection", 
            showlegend=True,
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            hovermode='x unified'
        )

        fig.show()
        import plotly.express as px
        fig2= go.Figure()
        fig2.add_trace(go.Scatter(x=fpr, y=tpr, name="Model",fill="tonexty"))
        fig2.add_trace(go.Scatter(x=[0,1], y=[0,1], name="Randomness"))

        fig2.update_layout(
            height=400, 
            width=600,
            title="AUC-ROC curve", 
            showlegend=True,
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            hovermode='x unified'
        )
        
        fig2.show()

    threshold_index = np.argmax(f1[:-1])
    threshold = thresholds[threshold_index]

    return threshold, J_statistic


def evaluation_metrics(model, model_type, threshold, X, y):
    """ 
    Evaluates the model.

    Arguments:
        model -- the classifier
        model_type -- 'rf' for random forest model or 'tcnn' for tcnn model
        threshold -- the threshold of the classifier
        X -- X dataset for the evaluation process
        y -- y dataset for the evaluation process

    Returns:
        accuracy -- model accuracy
        precision -- model precision
        recall -- model recall
        f1 -- model f1 score
        conf_matrix -- model confusion matrix
    """
    if model_type == 'rf':
        y_proba = model.predict_proba(X)[:,1]
    elif model_type == 'tcnn':
        y_proba = model(X)
        y_proba = y_proba.detach().numpy().reshape(-1,)
        y = y.numpy().reshape(-1,)
    else:
        raise ValueError("model_type values should be 'rf' ot 'tcnn'.")

    y_pred = np.where(y_proba >= threshold, 1, 0)

    accuracy = accuracy_score(y, y_pred)
    recall = recall_score(y, y_pred)
    precision = precision_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    auc_roc = float(roc_auc_score(y, y_proba))
    conf_matrix = confusion_matrix(y, y_pred)

    return accuracy, precision, recall, f1, auc_roc, conf_matrix


def model_evaluation(model,model_type,threshold,X_train,y_train,X_val,y_val,X_test,y_test):

    train_metrics = evaluation_metrics(model, model_type, threshold, X_train, y_train)
    val_metrics = evaluation_metrics(model, model_type, threshold, X_val, y_val)
    test_metrics = evaluation_metrics(model, model_type, threshold, X_test, y_test)

    train_l = [i for i in train_metrics[:-1]] + train_metrics[-1].flatten().tolist()
    val_l = [i for i in val_metrics[:-1]] + val_metrics[-1].flatten().tolist()
    test_l = [i for i in test_metrics[:-1]] + test_metrics[-1].flatten().tolist()

    eval_df = pd.DataFrame({
        'train':train_l,
        'val':val_l,
        'test':test_l,
    },index = ['accuracy', 'precision', 'recall', 'f1', 'aucroc', 'tn', 'fn', 'fp', 'tp']).T

    return eval_df



if __name__=='__main__':

    import joblib
    import torch

    df = load_data("AAPLUSD","./data/")

    train, val, test = split_dataset(df)

    # tcnn
    train_scaled, val_scaled, test_scaled = scale_datasets(train, val, test)

    X_train, y_train = create_dataset_tcnn(train_scaled, lookback=10)
    X_val, y_val = create_dataset_tcnn(val_scaled, lookback=10)
    X_test, y_test = create_dataset_tcnn(test_scaled, lookback=10)

    #  rf
    train_rf = feature_engineering_rf(train)
    val_rf = feature_engineering_rf(val)
    test_rf = feature_engineering_rf(test)

    datasets = prepare_datasets_rf(train_rf, val_rf, test_rf)

    rf_model = joblib.load("./models/rf.joblib")
    tcnn_model = torch.load("./models/tcnn.pth", weights_only=False)

    rf_best_f1, rf_J_stat = choose_threshold(rf_model, 'rf', datasets['X_val'], datasets['y_val'])
    tcnn_best_f1, tcnn_J_stat = choose_threshold(tcnn_model, 'tcnn', X_val, y_val)

    rf_eval = model_evaluation(rf_model,'rf',rf_J_stat,datasets['X_train'],
                 datasets['y_train'],datasets['X_val'],datasets['y_val'],
                 datasets['X_test'],datasets['y_test'])
    

    tcnn_eval = model_evaluation(tcnn_model,'tcnn',tcnn_J_stat,X_train,y_train,X_val,y_val,X_test,y_test)
    
    print("Random forest:")
    print(rf_eval)
    print("")
    print("TCNN:")
    print(tcnn_eval)

