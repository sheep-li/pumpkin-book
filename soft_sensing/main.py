import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from data_loader import load_data, align_data, split_data
from feature_selector import select_variables
from models import OptimizedModel

def main():
    print("Starting Soft Sensing Pipeline...")

    # 1. Configuration
    process_file = 'soft_sensing/process_data.xlsx'
    lab_file = 'soft_sensing/lab_data.xlsx'
    output_file = 'soft_sensing/test_results.xlsx'
    target_var = 'Y_target'

    # 2. Load Data
    print("\n[Step 1] Loading Data...")
    process_df, process_time_col = load_data(process_file)
    lab_df, lab_time_col = load_data(lab_file)
    print(f"Loaded Process Data: {process_df.shape}, Lab Data: {lab_df.shape}")

    # 3. Alignment
    print("\n[Step 2] Aligning Data...")
    aligned_df = align_data(process_df, lab_df, process_time_col, lab_time_col)
    print(f"Aligned Data Shape: {aligned_df.shape}")

    # 4. Feature Selection
    print("\n[Step 3] Feature Selection...")
    # Separate X and y just for selection logic (using all data for selection insight,
    # though strictly should be done on train split to avoid leakage.
    # Let's do it on Train set later to be correct)

    # First, let's split the data to avoid leakage
    X_train_full, y_train_full, X_val, y_val, X_test, y_test = split_data(
        aligned_df, target_var, time_col=lab_time_col, train_ratio=0.7, val_ratio=0.15
    )

    # Scale Data
    # Important: Fit scaler on training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_full)

    # Convert back to DataFrame for feature selector (needs columns)
    X_train_df = pd.DataFrame(X_train_scaled, columns=X_train_full.columns)

    # Select features using Training data
    # Select features with correlation > 0.3
    _, selected_features = select_variables(X_train_df, y_train_full, threshold=0.3)

    # Now transform Val and Test, keeping only selected features
    # Note: select_variables returns X with only selected columns, but we need to do the same for val/test
    # We need the indices of selected features
    selected_indices = [X_train_full.columns.get_loc(c) for c in selected_features]

    X_train_sel = X_train_scaled[:, selected_indices]
    X_val_sel = scaler.transform(X_val)[:, selected_indices]
    X_test_sel = scaler.transform(X_test)[:, selected_indices]

    if not selected_features:
        print("Warning: No features met threshold. Selecting top 3 instead.")
        _, selected_features = select_variables(X_train_df, y_train_full, k=3)
        # Update indices if we had to fallback
        selected_indices = [X_train_full.columns.get_loc(c) for c in selected_features]
        X_train_sel = X_train_scaled[:, selected_indices]
        X_val_sel = scaler.transform(X_val)[:, selected_indices]
        X_test_sel = scaler.transform(X_test)[:, selected_indices]

    print(f"Selected Features: {selected_features}")

    # 5. Model Training and Evaluation
    print("\n[Step 4] Model Training and Optimization...")

    models = ['pls', 'svr', 'lstm']
    results = {}
    predictions = {}

    for model_name in models:
        print(f"\n--- Training {model_name.upper()} ---")
        model = OptimizedModel(model_type=model_name)

        # Fit model
        model.fit(X_train_sel, y_train_full, X_val=X_val_sel, y_val=y_val)

        # Predict on Test Set
        y_pred = model.predict(X_test_sel)

        # Evaluate
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        print(f"{model_name.upper()} Test RMSE: {rmse:.4f}, R2: {r2:.4f}")

        results[model_name] = {'RMSE': rmse, 'R2': r2, 'Best Params': str(model.best_params_)}
        predictions[f'{model_name}_Pred'] = y_pred

    # 6. Save Results
    print("\n[Step 5] Saving Results...")

    # Create a DataFrame for Test Results
    test_results_df = pd.DataFrame({
        'Actual_Y': y_test.values
    })

    for key, preds in predictions.items():
        test_results_df[key] = preds

    # Create a DataFrame for Metrics
    metrics_df = pd.DataFrame(results).T

    # Write to Excel
    with pd.ExcelWriter(output_file) as writer:
        test_results_df.to_excel(writer, sheet_name='Test Predictions')
        metrics_df.to_excel(writer, sheet_name='Metrics')

    print(f"Results saved to {output_file}")

    # Validation check for the agent
    if os.path.exists(output_file):
        print("SUCCESS: Output file created.")
    else:
        print("ERROR: Output file not found.")

if __name__ == "__main__":
    main()
