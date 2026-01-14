import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


def get_price_series(df: pd.DataFrame, prefer: str = 'Adj Close') -> pd.Series:
	"""Return a 1-D price series from yf.download DataFrame.

	Handles both flat and MultiIndex columns. Falls back to 'Close' if preferred not found.
	Raises ValueError with helpful message if no usable price column is found.
	"""
	if df.empty:
		raise ValueError("Downloaded DataFrame is empty. Check network, ticker, or date range.")

	cols = df.columns
	# Simple case: flat columns with preferred column name
	if prefer in cols:
		series = df[prefer]
		if isinstance(series, pd.DataFrame):
			# unexpected DataFrame, pick first column
			return series.iloc[:, 0]
		return series

	# MultiIndex case: look for preferred in second level
	if isinstance(cols, pd.MultiIndex):
		# level 1 names may include 'Adj Close' or 'Close'
		level1 = cols.get_level_values(1)
		if prefer in level1:
			# xs returns DataFrame with top-level tickers as columns; pick the first column if many
			selected = df.xs(prefer, axis=1, level=1, drop_level=False)
			if isinstance(selected, pd.DataFrame):
				# If only one ticker, selected may still be a DataFrame with one column; return its first column
				return selected.iloc[:, 0]
			return selected

	# Fallback to 'Close' if Adj Close not found
	fallback = 'Close'
	if fallback in cols:
		series = df[fallback]
		if isinstance(series, pd.DataFrame):
			return series.iloc[:, 0]
		return series

	if isinstance(cols, pd.MultiIndex) and fallback in cols.get_level_values(1):
		selected = df.xs(fallback, axis=1, level=1, drop_level=False)
		return selected.iloc[:, 0]

	# If we get here, nothing was found
	raise ValueError(f"Neither '{prefer}' nor '{fallback}' found in DataFrame columns. Available columns: {list(cols)}")


def main():
	ticker = "AAPL"
	start = "2020-01-01"
	end = "2023-01-01"

	print(f"Downloading {ticker} from {start} to {end}...")
	data = yf.download(ticker, start=start, end=end)

	try:
		prices = get_price_series(data, prefer='Adj Close')
	except ValueError as e:
		# Print helpful diagnostics and re-raise so callers / users see it
		print("Error selecting price series:")
		print(e)
		print("DataFrame columns (preview):")
		print(data.columns)
		raise

	returns = prices.pct_change().dropna()

	confidence_level = 0.95
	VaR_historical = np.percentile(returns, (1 - confidence_level) * 100)

	print(f"Historical VaR (95% confidence level): {VaR_historical:.2%}")

	# Plot the historical returns and VaR threshold
	plt.figure(figsize=(10, 6))
	plt.hist(returns, bins=50, alpha=0.75, color='blue', edgecolor='black')
	plt.axvline(VaR_historical, color='red', linestyle='--', label=f'VaR (95%): {VaR_historical:.2%}')
	plt.title(f'Historical Returns of {ticker}')
	plt.xlabel('Returns')
	plt.ylabel('Frequency')
	plt.legend()
	plt.show()


if __name__ == '__main__':
	main()