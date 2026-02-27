import pandas as pd
import numpy as np

def select_variables(X, y, method='correlation', threshold=0.1, k=None):
    """
    Selects features based on their Pearson correlation with the target variable.

    Args:
        X: DataFrame of features.
        y: Series of target variable.
        method: Selection method (currently only 'correlation' is implemented).
        threshold: Minimum absolute correlation required to keep a feature.
        k: If set, selects top k features regardless of threshold.

    Returns:
        X_selected: DataFrame with selected features.
        selected_features: List of selected feature names.
    """
    if method == 'correlation':
        # Calculate correlation between each feature and the target
        correlations = X.apply(lambda x: x.corr(y))
        abs_correlations = correlations.abs()

        # Sort by absolute correlation descending
        sorted_corrs = abs_correlations.sort_values(ascending=False)

        if k is not None:
            # Select top k
            selected_features = sorted_corrs.head(k).index.tolist()
            print(f"Selected top {k} features: {selected_features}")
        else:
            # Select by threshold
            selected_features = sorted_corrs[sorted_corrs >= threshold].index.tolist()
            print(f"Selected {len(selected_features)} features with correlation >= {threshold}: {selected_features}")

        return X[selected_features], selected_features

    else:
        raise ValueError(f"Unknown selection method: {method}")

if __name__ == "__main__":
    # Test
    # Create dummy data
    df = pd.DataFrame({
        'A': np.random.rand(100),
        'B': np.random.rand(100),
        'C': np.random.rand(100) # Unrelated
    })
    # Make Y dependent on A and B
    y = 2 * df['A'] - 3 * df['B'] + np.random.normal(0, 0.1, 100)

    print("Testing Feature Selector...")
    X_sel, feats = select_variables(df, y, threshold=0.5)
    print(f"Selected: {feats}")

    X_sel_k, feats_k = select_variables(df, y, k=1)
    print(f"Top 1: {feats_k}")
