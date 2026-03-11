# Python Toolbox

A reusable collection of boilerplate code chunks for data analysis and machine learning workflows.

## What is this?

This repository contains `toolbox.py`, a single Python file with **copy-pasteable functions** organized by common data science tasks. Each function is:

- **Self-contained**: Works independently, can be copied into any project
- **Well-documented**: Includes docstrings explaining purpose and parameters
- **Customizable**: Has inline `# CHANGE:` comments marking lines to tweak
- **Production-ready**: Uses sensible defaults for common use cases

## Sections

| Section | Description |
|---------|-------------|
| **1. Data I/O & Inspection** | Load CSV, Excel, JSON, API data; inspect DataFrame structure |
| **2. Cleaning & Validation** | Handle missing values, coerce types, remove duplicates, detect outliers (IQR/z-score), apply suppression |
| **3. Transformation** | Groupby/agg, pivot (long-to-wide, wide-to-long), merge with validation, binning, lag/lead/rolling features |
| **4. EDA & Visualization** | Distribution plots, correlation matrices, time series charts, crosstabs |
| **5. Modeling** | Train/test split, linear/logistic regression, random forest with feature importance, cross-validation, confusion matrix, K-means clustering |
| **6. Export & Reporting** | Export to CSV/Excel, generate markdown summaries, save plots |

## Installation

```bash
# Clone the repository
git clone https://github.com/nikolaustaylor/python-toolbox.git
cd python-toolbox

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Option 1: Import the entire module

```python
import toolbox as tb

# Load and inspect data
df = tb.load_csv('data.csv')
tb.inspect_data(df)

# Clean data
df = tb.handle_missing_values(df, strategy='median')
df = tb.remove_duplicates(df)

# Visualize
fig = tb.plot_distributions(df)

# Model
X_train, X_test, y_train, y_test = tb.train_test_split_data(df, target_col='target')
results = tb.fit_random_forest(X_train, y_train, X_test, y_test)
```

### Option 2: Copy individual functions

Each function is designed to be copied directly into your project. Just copy the function you need along with its required imports.

```python
# Copy just what you need
from toolbox import load_csv, inspect_data, detect_outliers_iqr
```

## Customization

Look for `# CHANGE:` comments throughout the code to identify lines you should modify for your specific use case:

```python
df = pd.read_csv(
    filepath,
    # CHANGE: set encoding if needed (e.g., 'latin-1', 'cp1252')
    encoding='utf-8',
    # CHANGE: set separator if not comma (e.g., ';', '\t')
    sep=',',
    ...
)
```

## Dependencies

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- requests
- openpyxl

See `requirements.txt` for version specifications.

## Examples

Run the module directly to see example usage:

```bash
python toolbox.py
```

This will demonstrate data inspection, outlier detection, and groupby aggregation with sample data.

## License

MIT License - feel free to use, modify, and distribute.
