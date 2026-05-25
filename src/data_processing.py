import os
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import yfinance as yf


def load_data(
    pair,
    data_dir
):
    
    """ 
    Load and process the dataset

    Arguments:
        pair -- string, the pair that we are looking at
        data_dir -- string, directory from which to load the dataset

    Returns:
        df -- DataFrame, the processed dataset
    """
    
    df = pd.read_pickle(data_dir+pair+".pkl")

    df = pd.DataFrame(df.values,columns=[i[0] for i in df.columns])

    # Calculate Daily_Return & Extreme_Event tommorow
    df["Daily_Return"] = df["Adj Close"].rolling(window=2).apply(lambda x: 100 * (x.iloc[1] - x.iloc[0]) / x.iloc[0])
    df["Extreme_Event"] = np.where( (df["Daily_Return"] > 2) | (df["Daily_Return"] < -2), 1, 0)
    # shift so that value indicates tommorow's event
    df["Extreme_Event"] = df["Extreme_Event"].shift(-1)
    # drop Na values appeared due to shifts
    df = df.dropna().reset_index(drop=True)

    # Keep only features and target variable
    df = df[["Open","High","Low","Close","Volume","Daily_Return","Extreme_Event"]]

    return df



def split_dataset(
    df,
    train_pc = 0.7,
    val_pc = 0.15
):
    """ 
    Splits the dataset into train, val and test in a sequence.

    Arguments:
        df -- DataFrame, the dataframe to be split
        train_pc -- float < 1.0, train dataset percentage
        val_pc -- float < 1.0, validation dataset percentage

    Returns:
        a tuple of train, val, and test datasets
    """
    
    test_pc = 1 - (train_pc + val_pc)
    assert test_pc > 0, "train_pc + val_pc must be lower than 1 so that a test dataset can be defined."

    # calculate train and validation threshold
    train_thresh = int(train_pc * df.shape[0])
    val_thresh = int((train_pc + val_pc) * df.shape[0])
    # split the dataset
    train = df.iloc[:train_thresh,:].copy()
    val = df.iloc[train_thresh:val_thresh,:].copy()
    test = df.iloc[val_thresh:,:].copy()

    return train, val, test


def feature_engineering_rf(
    df,
    lookback = 10
    ):

    """ 
    Creates features as a function of time
    (feature__t, feature__t-1, .. ,feature__t-(lookback-1)) for random forest.

    Arguments:
        df -- the dataset in which the new features are created
        lookback -- how many days to look in the past

    Returns:
        the updated dataseet with the extra features.
    """
    df = df.copy()
    
    for col in [i for i in df.columns if i!="Extreme_Event"]:
        for i in range(0, lookback, 1):
            
            if i == 0:
                df[f'{col}__t'] = df[col].values
            else:
                df[f'{col}__t-{str(i)}'] = df[col].shift(i).values

    df = df.dropna()

    return df



def prepare_datasets_rf(train, val, test):

    """
    Split datasets in features and target variables (X, y).
    """

    datasets = {}

    datasets["X_train"] = train.filter(like="__t").copy()
    datasets["X_val"] = val.filter(like="__t").copy()
    datasets["X_test"] = test.filter(like="__t").copy()

    datasets["y_train"] = train["Extreme_Event"].copy()
    datasets["y_val"] = val["Extreme_Event"].copy()
    datasets["y_test"] = test["Extreme_Event"].copy()

    datasets["X_dev"] = pd.concat([datasets["X_train"], datasets["X_val"]])
    datasets["y_dev"] = pd.concat([datasets["y_train"], datasets["y_val"]])

    return datasets




def create_dataset_tcnn(df, lookback=10):
    data=[]
    for i in range(df.shape[0]-lookback+1):
        data.append(df[i:i+lookback].values.T)
    
    data = np.array(data)

    X=data[:,:-1,:]
    y=data[:,-1,-1].reshape(-1,1)

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    return X, y



def scale_datasets(train, val, test):

    train_scaled = train.copy()
    val_scaled = val.copy()
    test_scaled = test.copy()

    scaler = StandardScaler()

    scaler.fit(pd.concat([train_scaled.iloc[:,:-1], val_scaled.iloc[:,:-1]]))

    train_scaled[train_scaled.columns[:-1]] = scaler.transform(train_scaled.iloc[:,:-1])
    val_scaled[train_scaled.columns[:-1]] = scaler.transform(val_scaled.iloc[:,:-1])
    test_scaled[train_scaled.columns[:-1]] = scaler.transform(test_scaled.iloc[:,:-1])

    return train_scaled, val_scaled, test_scaled




if __name__=='__main__':

    if not os.path.exists('./data/'):
        os.makedirs('./data/')

        df = yf.download('AAPL',start="2015-01-01",end="2024-01-01", auto_adjust=False)

        df = df.sort_values('Date',ascending=True)

        df.to_pickle('./data/AAPLUSD.pkl')

    df = load_data("AAPLUSD","./data/")

    print(df.head())
    
    train, val, test = split_dataset(df)
    