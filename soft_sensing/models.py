import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import copy

def calculate_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def create_sliding_windows(data, targets, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length)])
        y.append(targets[i + seq_length])
    return np.array(X), np.array(y)

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def run_models(train_df, val_df, test_df, features, target_col):
    X_train = train_df[features].values
    y_train = train_df[target_col].values
    X_val = val_df[features].values
    y_val = val_df[target_col].values
    X_test = test_df[features].values
    y_test = test_df[target_col].values

    # Scaling
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_test_scaled = scaler_X.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

    results = {}
    test_predictions = pd.DataFrame({'True_Value': y_test})

    # ==========================
    # SVR
    # ==========================
    best_svr_rmse = float('inf')
    best_svr = None
    for C in [0.1, 1, 10]:
        for epsilon in [0.01, 0.1, 0.2]:
            svr = SVR(C=C, epsilon=epsilon)
            svr.fit(X_train_scaled, y_train_scaled)
            val_preds = svr.predict(X_val_scaled)
            val_rmse = calculate_rmse(y_val_scaled, val_preds)
            if val_rmse < best_svr_rmse:
                best_svr_rmse = val_rmse
                best_svr = svr

    test_preds_svr_scaled = best_svr.predict(X_test_scaled)
    test_preds_svr = scaler_y.inverse_transform(test_preds_svr_scaled.reshape(-1, 1)).flatten()
    svr_rmse = calculate_rmse(y_test, test_preds_svr)
    results['SVR'] = svr_rmse
    test_predictions['SVR_Pred'] = test_preds_svr

    # ==========================
    # PLS
    # ==========================
    best_pls_rmse = float('inf')
    best_pls = None
    max_comp = min(10, X_train_scaled.shape[1])
    for n_comp in range(1, max_comp + 1):
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_train_scaled, y_train_scaled)
        val_preds = pls.predict(X_val_scaled).flatten()
        val_rmse = calculate_rmse(y_val_scaled, val_preds)
        if val_rmse < best_pls_rmse:
            best_pls_rmse = val_rmse
            best_pls = pls

    test_preds_pls_scaled = best_pls.predict(X_test_scaled).flatten()
    test_preds_pls = scaler_y.inverse_transform(test_preds_pls_scaled.reshape(-1, 1)).flatten()
    pls_rmse = calculate_rmse(y_test, test_preds_pls)
    results['PLS'] = pls_rmse
    test_predictions['PLS_Pred'] = test_preds_pls

    # ==========================
    # LSTM
    # ==========================
    best_lstm_rmse = float('inf')
    best_lstm_state = None
    best_seq_length = 3
    best_hidden_size = 16

    for seq_length in [3, 5]:
        for hidden_size in [16, 32]:
            for lr in [0.01, 0.001]:
                # Require enough data for sequence
                if len(X_train_scaled) <= seq_length or len(X_val_scaled) <= seq_length:
                    continue

                X_train_seq, y_train_seq = create_sliding_windows(X_train_scaled, y_train_scaled, seq_length)
                X_val_seq, y_val_seq = create_sliding_windows(X_val_scaled, y_val_scaled, seq_length)

                train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train_seq), torch.FloatTensor(y_train_seq)), batch_size=16, shuffle=False)

                model = SimpleLSTM(X_train_seq.shape[2], hidden_size)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                for epoch in range(50):
                    model.train()
                    for batch_x, batch_y in train_loader:
                        optimizer.zero_grad()
                        outputs = model(batch_x)
                        loss = criterion(outputs.view(-1), batch_y.view(-1))
                        loss.backward()
                        optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(torch.FloatTensor(X_val_seq))
                    val_loss = criterion(val_outputs.view(-1), torch.FloatTensor(y_val_seq).view(-1)).item()
                    val_rmse_scaled = np.sqrt(val_loss)

                    if val_rmse_scaled < best_lstm_rmse:
                        best_lstm_rmse = val_rmse_scaled
                        best_lstm_state = copy.deepcopy(model.state_dict())
                        best_seq_length = seq_length
                        best_hidden_size = hidden_size

    # Evaluate best LSTM on test set
    if best_lstm_state is not None and len(X_test_scaled) > best_seq_length:
        X_test_seq, y_test_seq = create_sliding_windows(X_test_scaled, y_test_scaled, best_seq_length)
        best_model = SimpleLSTM(X_train_scaled.shape[1], best_hidden_size)
        best_model.load_state_dict(best_lstm_state)
        best_model.eval()

        with torch.no_grad():
            test_outputs_scaled = best_model(torch.FloatTensor(X_test_seq)).numpy().flatten()

        test_preds_lstm = scaler_y.inverse_transform(test_outputs_scaled.reshape(-1, 1)).flatten()

        # We need to align the predictions with the original test dataframe,
        # dropping the first 'seq_length' rows which cannot be predicted
        lstm_preds_padded = np.pad(test_preds_lstm, (best_seq_length, 0), constant_values=np.nan)

        # Calculate RMSE only on the predicted part
        lstm_rmse = calculate_rmse(y_test[best_seq_length:], test_preds_lstm)
        results['LSTM'] = lstm_rmse
        test_predictions['LSTM_Pred'] = lstm_preds_padded
    else:
        results['LSTM'] = np.nan
        test_predictions['LSTM_Pred'] = np.nan

    return results, test_predictions

def save_results(test_predictions, results, output_file):
    # Save predictions and metrics to Excel
    with pd.ExcelWriter(output_file) as writer:
        test_predictions.to_excel(writer, sheet_name='Test_Predictions', index=False)
        pd.DataFrame(list(results.items()), columns=['Model', 'RMSE']).to_excel(writer, sheet_name='Metrics', index=False)
