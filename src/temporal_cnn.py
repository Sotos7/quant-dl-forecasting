import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import copy
import os

torch.manual_seed(0)

from src.data_processing import *


class TCNN(nn.Module):
    def __init__(self, n_inputs, n_outputs, sequence_length, kernel_size_1, kernel_size_2, 
                 padding_1, padding_2, dilation_1, dilation_2, stride_1=1, stride_2=1, 
                 dropout_1=0.2, dropout_2=0.2):
        super(TCNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=n_inputs, out_channels=6, kernel_size=kernel_size_1,
                                stride=stride_1, padding=padding_1, dilation=dilation_1)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout_1)
        self.conv2 = nn.Conv1d(in_channels=n_inputs, out_channels=6, kernel_size=kernel_size_2,
                                stride=stride_2, padding=padding_2, dilation=dilation_2)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout_2)
        self.flatten = nn.Flatten()
        self.dense = nn.Linear(in_features=n_inputs*(sequence_length + padding_1 + padding_2),
                                out_features=2)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.drop1(x)
        x = self.relu2(self.conv2(x))
        x = self.drop2(x)
        x = self.flatten(x)
        x = self.dense(x)
        x = self.softmax(x)[:,0].reshape(-1,1)
        return x
    

class EarlyStopping:
    def __init__(self, patience=5, delta=0):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.early_stop = False
        self.counter = 0
        self.best_model_state = None

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.best_model_state = copy.deepcopy(model.state_dict())
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0

    def load_best_model(self, model):
        model.load_state_dict(self.best_model_state)


    
def train_tcnn(model, X_train, y_train, X_test, y_test, n_epochs=50, 
               lr=10**-4, batch_size=32, l2_reg=0, use_early_stopping=True, delta=0, patience=5):
    loss_fn = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=l2_reg)
    
    trainloader = data.DataLoader(data.TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    testloader = data.DataLoader(data.TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=True)

    early_stopping = EarlyStopping(patience=patience, delta=delta)

    for epoch in range(n_epochs):
        model.train()
        train_loss = 0
        count = 0
        for X_batch, y_batch in trainloader:
            # forward, backward, and then weight update
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            train_loss += loss
            count += 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_loss = train_loss / count
    
        model.eval()
        test_loss = 0
        count = 0
        with torch.no_grad():
            for X_batch, y_batch in testloader:
                y_pred = model(X_batch)
                loss = loss_fn(y_pred, y_batch)
                test_loss += loss
                count += 1
            test_loss = test_loss / count

        print(f"Epoch {epoch}: model train loss {train_loss}, test loss {test_loss}")

        if use_early_stopping:
            early_stopping(test_loss, model)
            if early_stopping.early_stop:
                early_stopping.load_best_model(model)
                print("Early stopping")
                break


if __name__=='__main__':

    df = load_data("AAPLUSD","./data/")

    train, val, test = split_dataset(df)

    train_scaled, val_scaled, test_scaled = scale_datasets(train, val, test)

    X_train, y_train = create_dataset_tcnn(train_scaled, lookback=10)
    X_val, y_val = create_dataset_tcnn(val_scaled, lookback=10)
    X_test, y_test = create_dataset_tcnn(test_scaled, lookback=10)

    model = TCNN(
        X_train.shape[1],
        X_train.shape[1],
        sequence_length=10,
        kernel_size_1=3,
        kernel_size_2=3,
        padding_1=2,
        padding_2=4,
        dilation_1=1,
        dilation_2=2,
        dropout_1=0.2,
        dropout_2=0.2
        )

    train_tcnn(model, X_train, y_train, X_val, y_val, n_epochs=1000, delta=-0.005, l2_reg=0.05)

    if not os.path.exists('./models/'):
        os.makedirs('./models/')
    
    # torch.save(model.state_dict(), "./models/tcnn.pth")
    torch.save(model, "./models/tcnn.pth")
        