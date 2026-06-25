# Data Transformation for Trading Models

## Project Overview

This project implements a complete data transformation and exploratory data analysis workflow for financial and macroeconomic datasets. The goal is to practice the early stages of a machine learning pipeline, including data ingestion from a remote source, data cleaning, missing value handling, datetime alignment, time series resampling, feature standardization, exploratory data analysis, and exporting transformed datasets for downstream modeling tasks.

The analysis uses historical stock prices for **Apple** and **Microsoft**, together with macroeconomic indicators such as **GDP**, **monthly inflation**, and the **Consumer Price Index (CPI)**. The final notebook prepares these datasets for future trading model development by transforming raw inputs into cleaner, analysis-ready datasets.

---

## Important Reproducibility Note

All source datasets are imported directly from the provided GitHub repository using `pandas.read_csv()` and raw GitHub URLs. This ensures that the notebook is reproducible and does not depend on local CSV copies.

```python
base_url = "https://raw.githubusercontent.com/udacity/CD13649-Project/main/Project/"

gdp = pd.read_csv(base_url + "GDP.csv")
inflation = pd.read_csv(base_url + "inflation_monthly.csv")
apple = pd.read_csv(base_url + "apple_historical_data.csv")
microsoft = pd.read_csv(base_url + "microsoft_historical_data.csv")
cpi = pd.read_csv(base_url + "consumer_price_index.csv")
```

---

## Dataset Description

| Dataset | File Name | Description |
|---|---|---|
| GDP | `GDP.csv` | Historical GDP data used as a macroeconomic indicator. |
| Inflation | `inflation_monthly.csv` | Monthly inflation data used for date alignment, resampling, and correlation analysis. |
| Apple Stock Prices | `apple_historical_data.csv` | Historical Apple stock price data including open, close, high, and low prices. |
| Microsoft Stock Prices | `microsoft_historical_data.csv` | Historical Microsoft stock price data including open, close, high, and low prices. |
| Consumer Price Index | `consumer_price_index.csv` | CPI data used as an additional macroeconomic dataset. |

---

## Project Objectives

The main objectives of this project are:

- Import all datasets directly from the provided GitHub repository.
- Verify successful ingestion using `.head()`, `.info()`, and `.describe()`.
- Check for missing data and apply forward fill where appropriate.
- Remove special characters such as dollar signs from stock price columns.
- Convert date columns into Pandas datetime format.
- Align monthly inflation dates to the end of each month.
- Upsample monthly inflation data to weekly frequency using interpolation.
- Downsample monthly inflation data to quarterly frequency using the mean.
- Standardize GDP values using the standard score formula.
- Calculate Apple and Microsoft daily returns.
- Convert daily stock returns into monthly compounded returns.
- Calculate inflation percentage change.
- Build a 3x3 correlation heatmap between Apple returns, Microsoft returns, and inflation change.
- Calculate Apple rolling weekly volatility from returns using a 7-calendar-day rolling window.
- Plot Apple closing price and rolling weekly volatility using two y-axes.
- Export all modified DataFrames to CSV files.

---

## Project Structure

```text
Project-Data-Transformation/
│
├── Preparing-for-data-analysis-project-student.ipynb
├── README.md
├── LICENSE.txt
│
├── screenshots/
│   ├── Apple_Open_vs_Close_Price.png
│   ├── Distribution_of_Apple's_Closing_Price.png
│   ├── Correlation_Heatmap.png
│   └── Apple_Close_Price_vs_Rolling_Weekly_Volatility.png
│
└── output/
    ├── gdp_transformed.csv
    ├── inflation_transformed.csv
    ├── apple_transformed.csv
    ├── microsoft_transformed.csv
    ├── consumer_price_index_transformed.csv
    ├── inflation_weekly.csv
    ├── inflation_quarterly.csv
    ├── apple_monthly_returns.csv
    ├── microsoft_monthly_returns.csv
    ├── correlation_dataset.csv
    ├── apple_rolling_weekly_volatility_full.csv
    └── apple_rolling_weekly_volatility_last_3_months.csv
```

> The `output/` folder is generated after running the export section of the notebook.

---

## Getting Started

### Prerequisites

To run this project locally, you need:

- Python 3.10 or higher
- Jupyter Notebook, JupyterLab, or VS Code with the Jupyter extension
- Internet access to load the datasets directly from GitHub

---

## Dependencies

The main Python libraries used in this project are:

```python
pandas
numpy
matplotlib
seaborn
os
```

Install the required packages with:

```bash
pip install pandas numpy matplotlib seaborn
```

If using a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Then install dependencies:

```bash
pip install pandas numpy matplotlib seaborn
```

---

## Installation and Usage

1. Clone or download the project repository.
2. Open the project folder in VS Code, Jupyter Notebook, or JupyterLab.
3. Open the notebook:

```text
Preparing-for-data-analysis-project-student.ipynb
```

4. Run the notebook cells from top to bottom.
5. Verify that datasets are loaded directly from GitHub.
6. Review the generated visualizations.
7. Check the exported datasets inside the `output/` folder.

---

## Data Processing Workflow

### 1. Data Ingestion from GitHub

The project loads all CSV files directly from the provided GitHub repository using Pandas and raw GitHub URLs.

```python
base_url = "https://raw.githubusercontent.com/udacity/CD13649-Project/main/Project/"

gdp = pd.read_csv(base_url + "GDP.csv")
inflation = pd.read_csv(base_url + "inflation_monthly.csv")
apple = pd.read_csv(base_url + "apple_historical_data.csv")
microsoft = pd.read_csv(base_url + "microsoft_historical_data.csv")
cpi = pd.read_csv(base_url + "consumer_price_index.csv")
```

The imported datasets are verified using:

```python
df.head()
df.info()
df.describe()
```

---

### 2. Missing Data Handling

Missing values are checked using:

```python
apple.isnull().sum()
```

Forward fill is applied where needed:

```python
apple = apple.ffill()
```

This approach fills missing observations using the most recent available value.

---

### 3. Cleaning Numeric Columns

Some stock price columns include dollar signs. These symbols are removed before converting the columns to numeric format.

```python
def convert_dollar_columns_to_numeric(df, numeric_columns):
    for column in numeric_columns:
        df[column] = df[column].astype(str).str.replace("$", "", regex=False)
        df[column] = df[column].str.replace(",", "", regex=False)
        df[column] = pd.to_numeric(df[column], errors="coerce")
```

This step prepares Apple and Microsoft price columns for return calculations and plotting.

---

### 4. Datetime Conversion

Date columns are converted to Pandas datetime format:

```python
df[column] = pd.to_datetime(df[column])
```

This allows time-based filtering, resampling, indexing, and alignment across datasets.

---

### 5. Inflation Date Alignment

Monthly inflation data is aligned to the last day of the month using `MonthEnd(0)`:

```python
inflation[inflation_date_column] = inflation[inflation_date_column] + pd.offsets.MonthEnd(0)
```

This makes inflation observations easier to compare with other time series.

---

### 6. Inflation Resampling and Interpolation

Monthly inflation data is transformed into weekly and quarterly datasets.

#### Weekly Inflation Data

```python
inflation_weekly = inflation_indexed.resample("W").interpolate(method="linear")
```

#### Quarterly Inflation Data

```python
inflation_quarterly = inflation_indexed.resample("Q").mean()
```

The weekly dataset is created through interpolation, while the quarterly dataset uses the average value across each quarter.

---

### 7. GDP Standardization

GDP is standardized using the standard score formula:

```python
gdp["gdp_standardized"] = (gdp[gdp_column] - gdp[gdp_column].mean()) / gdp[gdp_column].std()
```

The resulting standardized feature has a mean close to 0 and a standard deviation close to 1.

---

## Return and Correlation Analysis

### Daily Returns

Daily returns are calculated for Apple and Microsoft using percentage change:

```python
apple["apple_return"] = apple[apple_close_column].pct_change()
microsoft["microsoft_return"] = microsoft[microsoft_close_column].pct_change()
```

Inflation change is also calculated using percentage change:

```python
inflation["inflation_change"] = inflation[inflation_column].pct_change()
```

---

### Monthly Compounded Returns

Daily stock returns are converted into monthly returns using compounding instead of a simple average. This is important because investment returns compound multiplicatively over time.

```python
def compound_returns(returns):
    returns = returns.dropna()
    if len(returns) == 0:
        return np.nan
    return (1 + returns).prod() - 1
```

Monthly Apple and Microsoft returns are then calculated with:

```python
apple_monthly_returns = (
    apple_returns_indexed["apple_return"]
    .resample("M")
    .apply(compound_returns)
    .to_frame("Apple_Return")
)

microsoft_monthly_returns = (
    microsoft_returns_indexed["microsoft_return"]
    .resample("M")
    .apply(compound_returns)
    .to_frame("Microsoft_Return")
)
```

---

### Correlation Dataset

Apple monthly returns, Microsoft monthly returns, and monthly inflation change are merged into a single DataFrame:

```python
correlation_df = pd.concat(
    [
        apple_monthly_returns,
        microsoft_monthly_returns,
        inflation_monthly_change
    ],
    axis=1
).dropna()
```

The correlation matrix is then calculated:

```python
correlation_matrix = correlation_df.corr()
```

---

## Exploratory Data Analysis

### Apple Open vs Close Price

The project plots Apple opening and closing prices for the most recent three months of available data.

![Apple Open vs Close Price](screenshots/Apple_Open_vs_Close_Price.png)

This chart compares Apple opening and closing prices across the selected period.

---

### Apple Closing Price Distribution

A histogram is used to visualize the distribution of Apple closing prices over the last three months.

![Distribution of Apple's Closing Price](screenshots/Distribution_of_Apple%27s_Closing_Price.png)

This chart shows the frequency distribution of Apple closing prices during the selected period.

---

### Correlation Heatmap

The heatmap shows pairwise correlations between Apple monthly compounded returns, Microsoft monthly compounded returns, and inflation change.

![Correlation Heatmap](screenshots/Correlation_Heatmap.png)

The heatmap includes:

- Apple monthly compounded returns
- Microsoft monthly compounded returns
- Monthly inflation change

---

### Apple Closing Price vs Rolling Weekly Volatility

Rolling weekly volatility is calculated from Apple daily returns using a 7-calendar-day rolling window. The rolling metric is computed on the full dataset first and then filtered to the last three months for visualization.

```python
apple_volatility_full["apple_daily_return"] = apple_volatility_full[apple_close_column].pct_change()

apple_volatility_full["rolling_weekly_volatility"] = (
    apple_volatility_full["apple_daily_return"]
    .rolling("7D")
    .std()
)
```

The closing price and rolling volatility are plotted on the same chart using two y-axes.

![Apple Close Price vs Rolling Weekly Volatility](screenshots/Apple_Close_Price_vs_Rolling_Weekly_Volatility.png)

This chart compares Apple closing price movement with short-term volatility of returns.

---

## Exported Data

After preprocessing and analysis, all modified datasets are exported as CSV files:

```python
gdp.to_csv("output/gdp_transformed.csv", index=False)
inflation.to_csv("output/inflation_transformed.csv", index=False)
apple.to_csv("output/apple_transformed.csv", index=False)
microsoft.to_csv("output/microsoft_transformed.csv", index=False)
cpi.to_csv("output/consumer_price_index_transformed.csv", index=False)

inflation_weekly.reset_index().to_csv("output/inflation_weekly.csv", index=False)
inflation_quarterly.reset_index().to_csv("output/inflation_quarterly.csv", index=False)

apple_monthly_returns.reset_index().to_csv("output/apple_monthly_returns.csv", index=False)
microsoft_monthly_returns.reset_index().to_csv("output/microsoft_monthly_returns.csv", index=False)
correlation_df.reset_index().to_csv("output/correlation_dataset.csv", index=False)

apple_volatility_full.reset_index().to_csv(
    "output/apple_rolling_weekly_volatility_full.csv",
    index=False
)

apple_volatility_last_3_months.reset_index().to_csv(
    "output/apple_rolling_weekly_volatility_last_3_months.csv",
    index=False
)
```

These exported files allow the transformed data to be reused without repeating the full preprocessing workflow.

---

## Key Results

This project demonstrates:

- Remote data ingestion from GitHub using Pandas.
- Data validation with `.head()`, `.info()`, and `.describe()`.
- Missing value handling with forward fill.
- Cleaning stock price fields and converting them to numeric values.
- Datetime conversion and alignment.
- Weekly and quarterly inflation resampling.
- GDP standardization.
- Correct monthly stock return calculation using compounded returns.
- Correlation analysis between Apple returns, Microsoft returns, and inflation change.
- Rolling weekly volatility calculated from returns rather than price levels.
- Complete export of all modified DataFrames.

---

## Testing and Validation

The project validates each processing step using:

- `.head()` to inspect the first rows of each dataset.
- `.info()` to confirm data types and non-null counts.
- `.describe()` to review summary statistics.
- `.isnull().sum()` to check missing values.
- Correlation matrix output to confirm the 3x3 structure.
- Visual plots to confirm trends and relationships.
- `os.listdir("output")` to verify that transformed CSV files are generated.

Example validation code:

```python
apple.info()
apple.isnull().sum()
gdp[["gdp_standardized"]].describe()
correlation_df.corr()
os.listdir("output")
```

---

## Built With

- [Python](https://www.python.org/) - Programming language used for data processing and analysis.
- [Pandas](https://pandas.pydata.org/) - Data manipulation and time series processing.
- [NumPy](https://numpy.org/) - Numerical operations used in return calculations.
- [Matplotlib](https://matplotlib.org/) - Data visualization library.
- [Seaborn](https://seaborn.pydata.org/) - Statistical visualization library used for the correlation heatmap.
- [Jupyter Notebook](https://jupyter.org/) - Interactive environment used to develop and document the workflow.

---

## Conclusion

This project provides a practical introduction to preparing financial and macroeconomic data for machine learning workflows. By combining remote data ingestion, data cleaning, feature transformation, time series resampling, compounded return calculation, rolling volatility analysis, and exploratory visualization, the notebook creates a reproducible foundation for future trading model development.

The final transformed datasets and visualizations make the project interpretable, reproducible, and ready for downstream analysis.

---

## License

This project includes a license file:

[License](LICENSE.txt)
