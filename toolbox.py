"""
Python Toolbox - Reusable Boilerplate for Data Analysis & Machine Learning

A collection of copy-pasteable code chunks organized by common data science tasks.
Each function is self-contained with sensible defaults and clearly marked customization points.

Author: Generated reference template
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Union, Tuple, Dict, Any

# =============================================================================
# SECTION 1: DATA I/O & INSPECTION
# =============================================================================

def load_csv(filepath: str, **kwargs) -> pd.DataFrame:
    """
    Load a CSV file into a DataFrame with common options.

    Args:
        filepath: Path to CSV file
        **kwargs: Additional pandas read_csv arguments

    Returns:
        pd.DataFrame: Loaded data
    """
    df = pd.read_csv(
        filepath,
        # CHANGE: set encoding if needed (e.g., 'latin-1', 'cp1252')
        encoding='utf-8',
        # CHANGE: set separator if not comma (e.g., ';', '\t')
        sep=',',
        # CHANGE: set to None if no header row
        header=0,
        # CHANGE: specify columns to parse as dates
        parse_dates=None,
        # CHANGE: set dtype dict for specific columns (e.g., {'id': str})
        dtype=None,
        **kwargs
    )
    return df


def load_excel(filepath: str, sheet_name: Union[str, int] = 0, **kwargs) -> pd.DataFrame:
    """
    Load an Excel file into a DataFrame.

    Args:
        filepath: Path to Excel file
        sheet_name: Sheet name or index (0-based)
        **kwargs: Additional pandas read_excel arguments

    Returns:
        pd.DataFrame: Loaded data
    """
    df = pd.read_excel(
        filepath,
        sheet_name=sheet_name,
        # CHANGE: specify header row (0-indexed) or None
        header=0,
        # CHANGE: specify columns to use (e.g., 'A:D' or [0, 1, 2])
        usecols=None,
        # CHANGE: specify rows to skip
        skiprows=None,
        **kwargs
    )
    return df


def load_json(filepath: str, orient: str = 'records', **kwargs) -> pd.DataFrame:
    """
    Load a JSON file into a DataFrame.

    Args:
        filepath: Path to JSON file
        orient: JSON structure ('records', 'columns', 'index', 'split', 'table')
        **kwargs: Additional pandas read_json arguments

    Returns:
        pd.DataFrame: Loaded data
    """
    df = pd.read_json(
        filepath,
        orient=orient,
        # CHANGE: set to True if JSON has datetime strings
        convert_dates=True,
        # CHANGE: set encoding if needed
        encoding='utf-8',
        **kwargs
    )
    return df


def fetch_api_data(url: str, params: Optional[Dict] = None,
                   headers: Optional[Dict] = None) -> pd.DataFrame:
    """
    Fetch data from a REST API and convert to DataFrame.

    Args:
        url: API endpoint URL
        params: Query parameters dict
        headers: Request headers dict

    Returns:
        pd.DataFrame: API response as DataFrame
    """
    import requests

    # CHANGE: set your default headers (e.g., API key)
    default_headers = {
        'Content-Type': 'application/json',
        # 'Authorization': 'Bearer YOUR_API_KEY'
    }
    if headers:
        default_headers.update(headers)

    response = requests.get(url, params=params, headers=default_headers)
    response.raise_for_status()

    data = response.json()

    # CHANGE: adjust based on API response structure
    # Common patterns: data['results'], data['data'], data['items']
    if isinstance(data, list):
        df = pd.DataFrame(data)
    elif isinstance(data, dict):
        # CHANGE: specify the key containing the data array
        df = pd.DataFrame(data.get('data', data))
    else:
        df = pd.DataFrame([data])

    return df


def inspect_data(df: pd.DataFrame, n_rows: int = 5) -> Dict[str, Any]:
    """
    Generate a comprehensive inspection report of a DataFrame.

    Args:
        df: DataFrame to inspect
        n_rows: Number of rows for head/tail preview

    Returns:
        dict: Inspection results
    """
    report = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing_counts': df.isnull().sum().to_dict(),
        'missing_pct': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        'unique_counts': df.nunique().to_dict(),
        'memory_mb': df.memory_usage(deep=True).sum() / 1024**2,
    }

    # Print summary
    print(f"Shape: {report['shape'][0]} rows x {report['shape'][1]} columns")
    print(f"Memory: {report['memory_mb']:.2f} MB")
    print("\nColumn Info:")
    print("-" * 60)

    for col in df.columns:
        dtype = report['dtypes'][col]
        missing = report['missing_counts'][col]
        missing_pct = report['missing_pct'][col]
        unique = report['unique_counts'][col]
        print(f"{col:30} | {str(dtype):15} | {missing:5} missing ({missing_pct:5.1f}%) | {unique:6} unique")

    print("\nHead:")
    print(df.head(n_rows))

    return report


# =============================================================================
# SECTION 2: CLEANING & VALIDATION
# =============================================================================

def handle_missing_values(df: pd.DataFrame,
                          strategy: str = 'drop',
                          fill_value: Any = None,
                          columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Handle missing values with various strategies.

    Args:
        df: Input DataFrame
        strategy: 'drop', 'fill', 'mean', 'median', 'mode', 'ffill', 'bfill'
        fill_value: Value to use when strategy='fill'
        columns: Specific columns to process (None = all columns)

    Returns:
        pd.DataFrame: Cleaned DataFrame
    """
    df = df.copy()
    cols = columns if columns else df.columns.tolist()

    if strategy == 'drop':
        # CHANGE: set 'any' or 'all' for row drop logic
        df = df.dropna(subset=cols, how='any')
    elif strategy == 'fill':
        df[cols] = df[cols].fillna(fill_value)
    elif strategy == 'mean':
        for col in cols:
            if df[col].dtype in ['int64', 'float64']:
                df[col] = df[col].fillna(df[col].mean())
    elif strategy == 'median':
        for col in cols:
            if df[col].dtype in ['int64', 'float64']:
                df[col] = df[col].fillna(df[col].median())
    elif strategy == 'mode':
        for col in cols:
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col] = df[col].fillna(mode_val[0])
    elif strategy == 'ffill':
        df[cols] = df[cols].ffill()
    elif strategy == 'bfill':
        df[cols] = df[cols].bfill()

    return df


def coerce_dtypes(df: pd.DataFrame,
                  dtype_map: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    Coerce column data types with error handling.

    Args:
        df: Input DataFrame
        dtype_map: Dict mapping column names to target dtypes

    Returns:
        pd.DataFrame: DataFrame with coerced types
    """
    df = df.copy()

    # CHANGE: define your type mappings
    if dtype_map is None:
        dtype_map = {
            # 'column_name': 'int64',
            # 'date_column': 'datetime64[ns]',
            # 'category_column': 'category',
        }

    for col, dtype in dtype_map.items():
        if col not in df.columns:
            print(f"Warning: Column '{col}' not found, skipping")
            continue

        try:
            if dtype == 'datetime64[ns]' or dtype == 'datetime':
                df[col] = pd.to_datetime(df[col], errors='coerce')
            elif dtype == 'numeric':
                df[col] = pd.to_numeric(df[col], errors='coerce')
            else:
                df[col] = df[col].astype(dtype)
        except Exception as e:
            print(f"Warning: Could not convert '{col}' to {dtype}: {e}")

    return df


def remove_duplicates(df: pd.DataFrame,
                      subset: Optional[List[str]] = None,
                      keep: str = 'first') -> pd.DataFrame:
    """
    Remove duplicate rows from DataFrame.

    Args:
        df: Input DataFrame
        subset: Columns to consider for duplicates (None = all)
        keep: 'first', 'last', or False (drop all duplicates)

    Returns:
        pd.DataFrame: Deduplicated DataFrame
    """
    original_count = len(df)

    # CHANGE: specify columns to check for duplicates
    df_clean = df.drop_duplicates(subset=subset, keep=keep)

    removed = original_count - len(df_clean)
    print(f"Removed {removed} duplicate rows ({removed/original_count*100:.1f}%)")

    return df_clean


def detect_outliers_iqr(df: pd.DataFrame,
                        column: str,
                        multiplier: float = 1.5) -> pd.DataFrame:
    """
    Detect outliers using the IQR (Interquartile Range) method.

    Args:
        df: Input DataFrame
        column: Column to check for outliers
        multiplier: IQR multiplier (1.5 = standard, 3.0 = extreme)

    Returns:
        pd.DataFrame: DataFrame with 'is_outlier' column added
    """
    df = df.copy()

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    # CHANGE: adjust multiplier for sensitivity (1.5 standard, 3.0 extreme only)
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR

    df['is_outlier'] = (df[column] < lower_bound) | (df[column] > upper_bound)

    outlier_count = df['is_outlier'].sum()
    print(f"Column '{column}': {outlier_count} outliers detected ({outlier_count/len(df)*100:.1f}%)")
    print(f"Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")

    return df


def detect_outliers_zscore(df: pd.DataFrame,
                           column: str,
                           threshold: float = 3.0) -> pd.DataFrame:
    """
    Detect outliers using Z-score method.

    Args:
        df: Input DataFrame
        column: Column to check for outliers
        threshold: Z-score threshold (typically 2.0-3.0)

    Returns:
        pd.DataFrame: DataFrame with 'is_outlier' and 'zscore' columns
    """
    df = df.copy()

    mean = df[column].mean()
    std = df[column].std()

    # CHANGE: adjust threshold (2.0 = more sensitive, 3.0 = standard)
    df['zscore'] = (df[column] - mean) / std
    df['is_outlier'] = df['zscore'].abs() > threshold

    outlier_count = df['is_outlier'].sum()
    print(f"Column '{column}': {outlier_count} outliers detected ({outlier_count/len(df)*100:.1f}%)")
    print(f"Threshold: |z| > {threshold}")

    return df


def apply_suppression_logic(df: pd.DataFrame,
                            value_col: str,
                            count_col: str,
                            min_count: int = 5,
                            suppress_value: str = '*') -> pd.DataFrame:
    """
    Apply data suppression for privacy/disclosure control.

    Args:
        df: Input DataFrame
        value_col: Column containing values to potentially suppress
        count_col: Column containing counts for suppression decision
        min_count: Minimum count threshold (suppress if below)
        suppress_value: Value to use for suppressed cells

    Returns:
        pd.DataFrame: DataFrame with suppression applied
    """
    df = df.copy()

    # CHANGE: adjust minimum count threshold per your requirements
    mask = df[count_col] < min_count

    suppressed_count = mask.sum()
    print(f"Suppressed {suppressed_count} values ({suppressed_count/len(df)*100:.1f}%)")

    # CHANGE: add additional columns to suppress if needed
    df.loc[mask, value_col] = suppress_value

    # CHANGE: uncomment to also suppress the count column
    # df.loc[mask, count_col] = suppress_value

    return df


# =============================================================================
# SECTION 3: TRANSFORMATION
# =============================================================================

def groupby_aggregate(df: pd.DataFrame,
                      group_cols: List[str],
                      agg_dict: Optional[Dict[str, Union[str, List[str]]]] = None) -> pd.DataFrame:
    """
    Perform groupby aggregation with multiple functions.

    Args:
        df: Input DataFrame
        group_cols: Columns to group by
        agg_dict: Dict mapping columns to aggregation functions

    Returns:
        pd.DataFrame: Aggregated DataFrame
    """
    # CHANGE: define your aggregation logic
    if agg_dict is None:
        agg_dict = {
            # 'numeric_col': ['sum', 'mean', 'count'],
            # 'value_col': 'sum',
            # 'count_col': 'count',
        }

    result = df.groupby(group_cols, as_index=False).agg(agg_dict)

    # Flatten column names if multi-level
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = ['_'.join(col).strip('_') for col in result.columns]

    return result


def pivot_long_to_wide(df: pd.DataFrame,
                       index_cols: List[str],
                       pivot_col: str,
                       value_col: str,
                       fill_value: Any = 0) -> pd.DataFrame:
    """
    Reshape data from long to wide format (pivot).

    Args:
        df: Input DataFrame in long format
        index_cols: Columns to use as row identifiers
        pivot_col: Column whose unique values become new columns
        value_col: Column containing values to fill the new columns
        fill_value: Value for missing combinations

    Returns:
        pd.DataFrame: Wide-format DataFrame
    """
    # CHANGE: set your index, pivot, and value columns
    result = df.pivot_table(
        index=index_cols,
        columns=pivot_col,
        values=value_col,
        # CHANGE: aggregation function if duplicates exist
        aggfunc='sum',
        fill_value=fill_value
    ).reset_index()

    # Flatten column names
    result.columns.name = None

    return result


def pivot_wide_to_long(df: pd.DataFrame,
                       id_vars: List[str],
                       value_vars: Optional[List[str]] = None,
                       var_name: str = 'variable',
                       value_name: str = 'value') -> pd.DataFrame:
    """
    Reshape data from wide to long format (melt/unpivot).

    Args:
        df: Input DataFrame in wide format
        id_vars: Columns to keep as identifiers
        value_vars: Columns to unpivot (None = all non-id columns)
        var_name: Name for the variable column
        value_name: Name for the value column

    Returns:
        pd.DataFrame: Long-format DataFrame
    """
    # CHANGE: set your id columns and value columns
    result = pd.melt(
        df,
        id_vars=id_vars,
        value_vars=value_vars,
        var_name=var_name,
        value_name=value_name
    )

    return result


def merge_with_validation(left: pd.DataFrame,
                          right: pd.DataFrame,
                          on: Optional[Union[str, List[str]]] = None,
                          how: str = 'left',
                          validate: Optional[str] = None,
                          indicator: bool = True) -> pd.DataFrame:
    """
    Merge two DataFrames with validation and diagnostics.

    Args:
        left: Left DataFrame
        right: Right DataFrame
        on: Column(s) to join on
        how: Join type ('left', 'right', 'inner', 'outer')
        validate: Validation type ('1:1', '1:m', 'm:1', 'm:m')
        indicator: Add _merge column showing join result

    Returns:
        pd.DataFrame: Merged DataFrame
    """
    # CHANGE: set join columns and type
    result = pd.merge(
        left, right,
        on=on,
        # CHANGE: use left_on/right_on if column names differ
        # left_on='left_col',
        # right_on='right_col',
        how=how,
        validate=validate,
        indicator=indicator,
        # CHANGE: suffix for overlapping columns
        suffixes=('_left', '_right')
    )

    if indicator:
        merge_stats = result['_merge'].value_counts()
        print("Merge diagnostics:")
        print(merge_stats)
        # CHANGE: set to True to keep _merge column
        # result = result.drop('_merge', axis=1)

    return result


def create_bins(df: pd.DataFrame,
                column: str,
                bins: Union[int, List[float]],
                labels: Optional[List[str]] = None,
                new_col_name: Optional[str] = None) -> pd.DataFrame:
    """
    Create binned/bucketed categories from numeric column.

    Args:
        df: Input DataFrame
        column: Numeric column to bin
        bins: Number of bins or list of bin edges
        labels: Labels for bins (length = bins - 1 if edges provided)
        new_col_name: Name for new binned column

    Returns:
        pd.DataFrame: DataFrame with binned column added
    """
    df = df.copy()

    if new_col_name is None:
        new_col_name = f"{column}_binned"

    # CHANGE: define custom bins and labels
    # Example: bins=[0, 18, 35, 50, 65, 100], labels=['<18', '18-34', '35-49', '50-64', '65+']

    df[new_col_name] = pd.cut(
        df[column],
        bins=bins,
        labels=labels,
        # CHANGE: set to True to include lowest value
        include_lowest=True
    )

    print(f"Bin distribution for '{new_col_name}':")
    print(df[new_col_name].value_counts().sort_index())

    return df


def add_lag_lead_rolling(df: pd.DataFrame,
                         column: str,
                         sort_cols: Optional[List[str]] = None,
                         group_cols: Optional[List[str]] = None,
                         lag_periods: List[int] = [1],
                         lead_periods: List[int] = [],
                         rolling_windows: List[int] = []) -> pd.DataFrame:
    """
    Add lag, lead, and rolling window features.

    Args:
        df: Input DataFrame
        column: Column to compute features on
        sort_cols: Columns to sort by before computing
        group_cols: Columns to group by (for panel data)
        lag_periods: List of lag periods to create
        lead_periods: List of lead periods to create
        rolling_windows: List of rolling window sizes

    Returns:
        pd.DataFrame: DataFrame with new features added
    """
    df = df.copy()

    # Sort if specified
    if sort_cols:
        df = df.sort_values(sort_cols)

    # CHANGE: set your grouping columns for panel data
    if group_cols:
        grouped = df.groupby(group_cols)[column]
    else:
        grouped = df[column]

    # Create lag features
    for lag in lag_periods:
        col_name = f"{column}_lag{lag}"
        if group_cols:
            df[col_name] = grouped.shift(lag)
        else:
            df[col_name] = grouped.shift(lag)

    # Create lead features
    for lead in lead_periods:
        col_name = f"{column}_lead{lead}"
        if group_cols:
            df[col_name] = grouped.shift(-lead)
        else:
            df[col_name] = grouped.shift(-lead)

    # Create rolling features
    # CHANGE: adjust rolling functions (mean, sum, std, min, max)
    for window in rolling_windows:
        if group_cols:
            df[f"{column}_rolling{window}_mean"] = grouped.transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
        else:
            df[f"{column}_rolling{window}_mean"] = df[column].rolling(window, min_periods=1).mean()

    return df


# =============================================================================
# SECTION 4: EDA & VISUALIZATION
# =============================================================================

def plot_distributions(df: pd.DataFrame,
                       columns: Optional[List[str]] = None,
                       figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
    """
    Plot distribution histograms for numeric columns.

    Args:
        df: Input DataFrame
        columns: Columns to plot (None = all numeric)
        figsize: Figure size tuple

    Returns:
        plt.Figure: Matplotlib figure object
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    n_cols = min(3, len(columns))
    n_rows = (len(columns) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.array(axes).flatten() if n_rows * n_cols > 1 else [axes]

    for i, col in enumerate(columns):
        ax = axes[i]
        # CHANGE: adjust bins, color, kde settings
        sns.histplot(df[col], ax=ax, kde=True, bins=30, color='steelblue')
        ax.set_title(f'Distribution of {col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')

    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    return fig


def plot_correlation_matrix(df: pd.DataFrame,
                            columns: Optional[List[str]] = None,
                            method: str = 'pearson',
                            figsize: Tuple[int, int] = (12, 10)) -> plt.Figure:
    """
    Plot correlation matrix heatmap.

    Args:
        df: Input DataFrame
        columns: Columns to include (None = all numeric)
        method: Correlation method ('pearson', 'spearman', 'kendall')
        figsize: Figure size tuple

    Returns:
        plt.Figure: Matplotlib figure object
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()

    corr_matrix = df[columns].corr(method=method)

    fig, ax = plt.subplots(figsize=figsize)

    # CHANGE: adjust colormap, annotation settings
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax
    )

    ax.set_title(f'Correlation Matrix ({method.title()})')
    plt.tight_layout()

    return fig


def plot_time_series(df: pd.DataFrame,
                     date_col: str,
                     value_cols: List[str],
                     figsize: Tuple[int, int] = (14, 6)) -> plt.Figure:
    """
    Plot time series line chart.

    Args:
        df: Input DataFrame
        date_col: Column containing dates
        value_cols: Columns to plot as lines
        figsize: Figure size tuple

    Returns:
        plt.Figure: Matplotlib figure object
    """
    df = df.copy()

    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(df[date_col])

    df = df.sort_values(date_col)

    fig, ax = plt.subplots(figsize=figsize)

    # CHANGE: customize colors, line styles
    colors = plt.cm.tab10(np.linspace(0, 1, len(value_cols)))

    for col, color in zip(value_cols, colors):
        ax.plot(df[date_col], df[col], label=col, color=color, linewidth=1.5)

    ax.set_xlabel('Date')
    ax.set_ylabel('Value')
    ax.set_title('Time Series Plot')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    # CHANGE: rotate x-axis labels if needed
    plt.xticks(rotation=45)
    plt.tight_layout()

    return fig


def create_crosstab(df: pd.DataFrame,
                    row_col: str,
                    col_col: str,
                    values_col: Optional[str] = None,
                    aggfunc: str = 'count',
                    normalize: Optional[str] = None) -> pd.DataFrame:
    """
    Create a crosstab (contingency table) for two categorical variables.

    Args:
        df: Input DataFrame
        row_col: Column for rows
        col_col: Column for columns
        values_col: Column for values (None for counts)
        aggfunc: Aggregation function ('count', 'sum', 'mean')
        normalize: Normalization ('index', 'columns', 'all', None)

    Returns:
        pd.DataFrame: Crosstab DataFrame
    """
    # CHANGE: set your row and column variables
    if values_col:
        result = pd.crosstab(
            df[row_col],
            df[col_col],
            values=df[values_col],
            aggfunc=aggfunc,
            normalize=normalize,
            margins=True
        )
    else:
        result = pd.crosstab(
            df[row_col],
            df[col_col],
            normalize=normalize,
            margins=True
        )

    return result


# =============================================================================
# SECTION 5: MODELING
# =============================================================================

def train_test_split_data(df: pd.DataFrame,
                          target_col: str,
                          test_size: float = 0.2,
                          random_state: int = 42,
                          stratify: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and test sets.

    Args:
        df: Input DataFrame
        target_col: Target/label column name
        test_size: Proportion for test set
        random_state: Random seed for reproducibility
        stratify: Whether to stratify split by target

    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import train_test_split

    # CHANGE: set your target column
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # CHANGE: specify feature columns if not using all
    # feature_cols = ['col1', 'col2', 'col3']
    # X = df[feature_cols]

    stratify_col = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col
    )

    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    return X_train, X_test, y_train, y_test


def fit_linear_regression(X_train: pd.DataFrame,
                          y_train: pd.Series,
                          X_test: pd.DataFrame,
                          y_test: pd.Series) -> Dict[str, Any]:
    """
    Fit and evaluate a linear regression model.

    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target

    Returns:
        dict: Model and evaluation metrics
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    # CHANGE: add regularization with Ridge or Lasso if needed
    # from sklearn.linear_model import Ridge, Lasso
    # model = Ridge(alpha=1.0)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        'model': model,
        'r2': r2_score(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'coefficients': dict(zip(X_train.columns, model.coef_)),
        'intercept': model.intercept_
    }

    print(f"R-squared: {metrics['r2']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"MAE: {metrics['mae']:.4f}")

    return metrics


def fit_logistic_regression(X_train: pd.DataFrame,
                            y_train: pd.Series,
                            X_test: pd.DataFrame,
                            y_test: pd.Series) -> Dict[str, Any]:
    """
    Fit and evaluate a logistic regression model.

    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target

    Returns:
        dict: Model and evaluation metrics
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    # CHANGE: adjust regularization, solver, max_iter as needed
    model = LogisticRegression(
        C=1.0,  # CHANGE: regularization strength (smaller = more regularization)
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        'model': model,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1': f1_score(y_test, y_pred, average='weighted'),
        'roc_auc': roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) == 2 else None,
        'coefficients': dict(zip(X_train.columns, model.coef_[0])),
    }

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    if metrics['roc_auc']:
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")

    return metrics


def fit_random_forest(X_train: pd.DataFrame,
                      y_train: pd.Series,
                      X_test: pd.DataFrame,
                      y_test: pd.Series,
                      task: str = 'classification') -> Dict[str, Any]:
    """
    Fit and evaluate a Random Forest model with feature importance.

    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        task: 'classification' or 'regression'

    Returns:
        dict: Model, metrics, and feature importance
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

    # CHANGE: tune hyperparameters
    params = {
        'n_estimators': 100,  # CHANGE: number of trees
        'max_depth': None,     # CHANGE: max tree depth (None = unlimited)
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'random_state': 42,
        'n_jobs': -1
    }

    if task == 'classification':
        model = RandomForestClassifier(**params)
    else:
        model = RandomForestRegressor(**params)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Feature importance
    importance_df = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    if task == 'classification':
        metrics = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'feature_importance': importance_df
        }
        print(f"Accuracy: {metrics['accuracy']:.4f}")
    else:
        metrics = {
            'model': model,
            'r2': r2_score(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'feature_importance': importance_df
        }
        print(f"R-squared: {metrics['r2']:.4f}")
        print(f"RMSE: {metrics['rmse']:.4f}")

    print("\nTop 10 Feature Importances:")
    print(importance_df.head(10).to_string(index=False))

    return metrics


def cross_validate_model(model, X: pd.DataFrame, y: pd.Series,
                         cv: int = 5,
                         scoring: str = 'accuracy') -> Dict[str, Any]:
    """
    Perform cross-validation on a model.

    Args:
        model: Scikit-learn model instance
        X: Features DataFrame
        y: Target Series
        cv: Number of folds
        scoring: Scoring metric

    Returns:
        dict: Cross-validation results
    """
    from sklearn.model_selection import cross_val_score, cross_val_predict

    # CHANGE: adjust scoring metric
    # Classification: 'accuracy', 'f1', 'precision', 'recall', 'roc_auc'
    # Regression: 'r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'

    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)

    results = {
        'scores': scores,
        'mean': scores.mean(),
        'std': scores.std(),
        'cv': cv,
        'scoring': scoring
    }

    print(f"Cross-Validation Results ({cv}-fold):")
    print(f"Metric: {scoring}")
    print(f"Scores: {scores.round(4)}")
    print(f"Mean: {results['mean']:.4f} (+/- {results['std']*2:.4f})")

    return results


def plot_confusion_matrix(y_true: pd.Series,
                          y_pred: np.ndarray,
                          labels: Optional[List[str]] = None,
                          figsize: Tuple[int, int] = (8, 6)) -> plt.Figure:
    """
    Plot confusion matrix for classification results.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels for display
        figsize: Figure size tuple

    Returns:
        plt.Figure: Matplotlib figure object
    """
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=figsize)

    # CHANGE: adjust colormap
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap='Blues', values_format='d')

    ax.set_title('Confusion Matrix')
    plt.tight_layout()

    return fig


def fit_kmeans_clustering(df: pd.DataFrame,
                          feature_cols: List[str],
                          n_clusters: int = 3,
                          scale_features: bool = True) -> Dict[str, Any]:
    """
    Perform K-Means clustering with evaluation metrics.

    Args:
        df: Input DataFrame
        feature_cols: Columns to use as features
        n_clusters: Number of clusters
        scale_features: Whether to standardize features

    Returns:
        dict: Clustering results and metrics
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score

    X = df[feature_cols].copy()

    # CHANGE: set to False if features are already scaled
    if scale_features:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values

    # CHANGE: adjust n_clusters, init method, n_init
    kmeans = KMeans(
        n_clusters=n_clusters,
        init='k-means++',
        n_init=10,
        random_state=42
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    silhouette = silhouette_score(X_scaled, cluster_labels)

    results = {
        'model': kmeans,
        'labels': cluster_labels,
        'centers': kmeans.cluster_centers_,
        'inertia': kmeans.inertia_,
        'silhouette_score': silhouette,
        'cluster_counts': pd.Series(cluster_labels).value_counts().sort_index()
    }

    print(f"K-Means Clustering (k={n_clusters}):")
    print(f"Silhouette Score: {silhouette:.4f}")
    print(f"Inertia: {results['inertia']:.2f}")
    print("\nCluster Distribution:")
    print(results['cluster_counts'])

    return results


# =============================================================================
# SECTION 6: EXPORT & REPORTING
# =============================================================================

def export_to_csv(df: pd.DataFrame,
                  filepath: str,
                  index: bool = False,
                  **kwargs) -> None:
    """
    Export DataFrame to CSV file.

    Args:
        df: DataFrame to export
        filepath: Output file path
        index: Whether to include index
        **kwargs: Additional pandas to_csv arguments
    """
    df.to_csv(
        filepath,
        index=index,
        # CHANGE: set encoding if needed
        encoding='utf-8',
        # CHANGE: set separator if not comma
        sep=',',
        **kwargs
    )
    print(f"Exported {len(df)} rows to {filepath}")


def export_to_excel(df: pd.DataFrame,
                    filepath: str,
                    sheet_name: str = 'Sheet1',
                    index: bool = False,
                    **kwargs) -> None:
    """
    Export DataFrame to Excel file.

    Args:
        df: DataFrame to export
        filepath: Output file path
        sheet_name: Name for the worksheet
        index: Whether to include index
        **kwargs: Additional pandas to_excel arguments
    """
    df.to_excel(
        filepath,
        sheet_name=sheet_name,
        index=index,
        # CHANGE: set engine if needed ('openpyxl' or 'xlsxwriter')
        engine='openpyxl',
        **kwargs
    )
    print(f"Exported {len(df)} rows to {filepath}")


def export_multiple_sheets(dfs: Dict[str, pd.DataFrame],
                           filepath: str,
                           index: bool = False) -> None:
    """
    Export multiple DataFrames to separate sheets in one Excel file.

    Args:
        dfs: Dict mapping sheet names to DataFrames
        filepath: Output file path
        index: Whether to include index
    """
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        for sheet_name, df in dfs.items():
            df.to_excel(writer, sheet_name=sheet_name, index=index)

    print(f"Exported {len(dfs)} sheets to {filepath}")


def generate_summary_markdown(df: pd.DataFrame,
                              title: str = 'Data Summary',
                              output_path: Optional[str] = None) -> str:
    """
    Generate a markdown summary report of a DataFrame.

    Args:
        df: DataFrame to summarize
        title: Report title
        output_path: Optional file path to save markdown

    Returns:
        str: Markdown formatted summary
    """
    lines = [
        f"# {title}",
        "",
        "## Overview",
        f"- **Rows**: {len(df):,}",
        f"- **Columns**: {len(df.columns)}",
        f"- **Memory Usage**: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
        "",
        "## Column Summary",
        "",
        "| Column | Type | Non-Null | Unique | Sample Values |",
        "|--------|------|----------|--------|---------------|"
    ]

    for col in df.columns:
        dtype = str(df[col].dtype)
        non_null = df[col].notna().sum()
        unique = df[col].nunique()
        sample = str(df[col].dropna().head(3).tolist())[:50]
        lines.append(f"| {col} | {dtype} | {non_null:,} | {unique:,} | {sample} |")

    # Numeric summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        lines.extend([
            "",
            "## Numeric Statistics",
            "",
            df[numeric_cols].describe().round(2).to_markdown()
        ])

    markdown = "\n".join(lines)

    if output_path:
        with open(output_path, 'w') as f:
            f.write(markdown)
        print(f"Summary saved to {output_path}")

    return markdown


def export_plot(fig: plt.Figure,
                filepath: str,
                dpi: int = 300,
                bbox_inches: str = 'tight') -> None:
    """
    Export a matplotlib figure to file.

    Args:
        fig: Matplotlib figure object
        filepath: Output file path (supports .png, .pdf, .svg, .jpg)
        dpi: Resolution for raster formats
        bbox_inches: Bounding box setting
    """
    # CHANGE: adjust dpi for higher/lower resolution
    fig.savefig(
        filepath,
        dpi=dpi,
        bbox_inches=bbox_inches,
        # CHANGE: set background color if needed
        facecolor='white',
        edgecolor='none'
    )
    print(f"Plot saved to {filepath}")


# =============================================================================
# MAIN - Example Usage
# =============================================================================

if __name__ == "__main__":
    # Example: Create sample data and demonstrate a few functions

    # Create sample DataFrame
    np.random.seed(42)
    sample_df = pd.DataFrame({
        'id': range(1, 101),
        'category': np.random.choice(['A', 'B', 'C'], 100),
        'value': np.random.normal(100, 20, 100),
        'count': np.random.poisson(10, 100),
        'date': pd.date_range('2024-01-01', periods=100, freq='D')
    })

    # Demonstrate inspection
    print("=" * 60)
    print("EXAMPLE: Data Inspection")
    print("=" * 60)
    report = inspect_data(sample_df)

    # Demonstrate outlier detection
    print("\n" + "=" * 60)
    print("EXAMPLE: Outlier Detection (IQR)")
    print("=" * 60)
    df_with_outliers = detect_outliers_iqr(sample_df, 'value')

    print("\n" + "=" * 60)
    print("EXAMPLE: Groupby Aggregation")
    print("=" * 60)
    agg_result = groupby_aggregate(
        sample_df,
        group_cols=['category'],
        agg_dict={'value': ['mean', 'sum'], 'count': 'sum'}
    )
    print(agg_result)

    print("\nToolbox ready! Import functions as needed for your analysis.")
