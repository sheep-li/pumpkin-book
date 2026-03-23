import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import copy
import warnings
warnings.filterwarnings('ignore')

def detect_time_col(df):
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    common_names = ['time', 'date', '时间', '日期', 'timestamp', 'datetime']
    for col in df.columns:
        if str(col).lower() in common_names:
            try:
                df[col] = pd.to_datetime(df[col])
                return col
            except:
                pass
    raise ValueError("Time column not found")

def load_and_align_data(lab_file, rt_file):
    df_lab = pd.read_excel(lab_file)
    df_rt = pd.read_excel(rt_file)

    lab_time_col = detect_time_col(df_lab)
    rt_time_col = detect_time_col(df_rt)

    df_lab = df_lab.sort_values(by=lab_time_col)
    df_rt = df_rt.sort_values(by=rt_time_col)

    df_merged = pd.merge_asof(
        df_lab, df_rt,
        left_on=lab_time_col,
        right_on=rt_time_col,
        direction='nearest'
    )
    return df_merged

def feature_selection(df, target_col):
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        raise ValueError(f"Target column {target_col} is not numeric or not found")

    correlations = numeric_df.corrwith(numeric_df[target_col])
    selected_features = correlations[abs(correlations) > 0.1].index.tolist()
    if target_col in selected_features:
        selected_features.remove(target_col)
    return selected_features

def split_data(df, selected_features, target_col):
    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    X = df[selected_features].values
    y = df[target_col].values

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return X_train, y_train, X_val, y_val, X_test, y_test

def train_svr(X_train, y_train, X_val, y_val):
    best_rmse = float('inf')
    best_model = None

    for C in [0.1, 1.0, 10.0]:
        for gamma in ['scale', 'auto', 0.1, 0.01]:
            model = Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(C=C, gamma=gamma))
            ])
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            rmse = float(np.sqrt(mean_squared_error(y_val, preds)))

            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model

    return best_model

def train_pls(X_train, y_train, X_val, y_val):
    best_rmse = float('inf')
    best_model = None
    max_components = min(10, X_train.shape[1])

    if max_components == 0:
        max_components = 1

    for n_components in range(1, max_components + 1):
        model = Pipeline([
            ('scaler', StandardScaler()),
            ('pls', PLSRegression(n_components=n_components))
        ])
        model.fit(X_train, y_train)
        preds = model.predict(X_val).flatten()
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

    return best_model

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

def train_lstm(X_train, y_train, X_val, y_val, patience=10, max_epochs=100):
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_val_scaled = scaler_X.transform(X_val)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(1)
    y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32).unsqueeze(1)
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).unsqueeze(1)
    y_val_tensor = torch.tensor(y_val_scaled, dtype=torch.float32).unsqueeze(1)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    model = LSTMModel(input_size=X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val_loss = float('inf')
    best_model_state = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_model_state)

    return model, scaler_X, scaler_y

def predict_lstm(model, scaler_X, scaler_y, X):
    model.eval()
    X_scaled = scaler_X.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        preds_scaled = model(X_tensor).numpy()
    preds = scaler_y.inverse_transform(preds_scaled).flatten()
    return preds

def main():
    parser = argparse.ArgumentParser(description="Soft Sensing Pipeline")
    parser.add_argument("lab_file", help="Path to laboratory data file (.xlsx)")
    parser.add_argument("rt_file", help="Path to real-time data file (.xlsx)")
    parser.add_argument("target_col", help="Target column name", nargs='?', default=None)
    parser.add_argument("-o", "--output_file", required=True, help="Path to output file (.xlsx)")

    args = parser.parse_args()

    print("Loading and aligning data...")
    df = load_and_align_data(args.lab_file, args.rt_file)

    # If no target column provided, assume it's the last column of lab data
    target_col = args.target_col
    if not target_col:
        df_lab = pd.read_excel(args.lab_file)
        target_col = df_lab.columns[-1]

    print(f"Target column: {target_col}")

    df = df.dropna(subset=[target_col])
    df = df.ffill().bfill().fillna(0)

    print("Selecting features...")
    selected_features = feature_selection(df, target_col)
    print(f"Selected {len(selected_features)} features.")

    if len(selected_features) == 0:
        print("Warning: No features selected (all correlations <= 0.1). Using all numeric features except target.")
        numeric_df = df.select_dtypes(include=[np.number])
        selected_features = numeric_df.columns.tolist()
        if target_col in selected_features:
            selected_features.remove(target_col)
        if len(selected_features) == 0:
            raise ValueError("No numeric features available to train models.")

    print("Splitting data...")
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(df, selected_features, target_col)

    print("Training SVR...")
    svr_model = train_svr(X_train, y_train, X_val, y_val)
    svr_preds = svr_model.predict(X_test)
    svr_rmse = float(np.sqrt(mean_squared_error(y_test, svr_preds)))

    print("Training PLS...")
    pls_model = train_pls(X_train, y_train, X_val, y_val)
    pls_preds = pls_model.predict(X_test).flatten()
    pls_rmse = float(np.sqrt(mean_squared_error(y_test, pls_preds)))

    print("Training LSTM...")
    lstm_model, lstm_scaler_X, lstm_scaler_y = train_lstm(X_train, y_train, X_val, y_val)
    lstm_preds = predict_lstm(lstm_model, lstm_scaler_X, lstm_scaler_y, X_test)
    lstm_rmse = float(np.sqrt(mean_squared_error(y_test, lstm_preds)))

    print("Evaluating...")
    print(f"SVR RMSE: {svr_rmse}")
    print(f"PLS RMSE: {pls_rmse}")
    print(f"LSTM RMSE: {lstm_rmse}")

    metrics = pd.DataFrame({
        "Model": ["SVR", "PLS", "LSTM"],
        "RMSE": [svr_rmse, pls_rmse, lstm_rmse]
    })

    predictions = pd.DataFrame({
        "True_Value": y_test,
        "SVR_Pred": svr_preds,
        "PLS_Pred": pls_preds,
        "LSTM_Pred": lstm_preds
    })

    print(f"Saving to {args.output_file}...")
    with pd.ExcelWriter(args.output_file) as writer:
        metrics.to_excel(writer, sheet_name="Metrics", index=False)
        predictions.to_excel(writer, sheet_name="Predictions", index=False)

    print("Done!")

if __name__ == "__main__":
    main()
