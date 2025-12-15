print("Hello World")

# %%
import numpy as np
import yfinance as yf
import pandas as pd
import requests
import matplotlib.pyplot as plt
import random 
import allantools
import time

random.seed(420)


# comprehensive ticker list
# %% 
### Step 0: Setup
root_dir = '/home/vinish/Stocks'
ticker_df = pd.read_csv(f"{root_dir}/other_data/nyse_tickers.csv")
tickers = ticker_df["tickers"]
tickers = np.array(tickers)

# %% 
# generate stock index to grab 1000 randomly selected stocks
N = 1001
ticker_index = np.random.randint(1, len(tickers), N)
tickers_pick = tickers[ticker_index]

# industry cross-walk
screener = pd.read_csv(f"{root_dir}/other_data/nasdaq_screener.csv")
industry_count = screener["Industry"].value_counts(dropna=False)
print(industry_count)


industry_counts = screener["Industry"].value_counts(dropna=False)
industry_percent = screener["Industry"].value_counts(dropna=False, normalize=True) * 100
pd.set_option('display.max_rows', None)
indus_df = pd.DataFrame({'count': industry_counts, 'percent': industry_percent})
indus_df = indus_df.reset_index()

screener.columns = ['ticker', 'name', 'last_sale', 'net_change', 'percent_change', 'market_cap_screen',
       'country', 'IPO_Year', 'Volume_screen', 'sector', 'industry']


# List to store figures and data
fig_list = []
data_list = []

# %%
def print_stock_plot(tickers_array, stock_index, industry=False, indus_data=None):

    # @Arg stock_index: index according to ticker_index 

    # by industry or not
    if not industry:
        stock = yf.Ticker(tickers_array[stock_index])
        data = stock.history(period="1y")
        data["ticker"] = tickers_array[stock_index]

        # Access key info (P/E ratio)
        info = stock.info
        pe_ratio = info.get("trailingPE")
        print("Trailing P/E:", pe_ratio)
        data["pe_ratio"] = pe_ratio
    else:
        # industry level data
        data = indus_data.copy()
        data = data[data["ticker"] == tickers_array[stock_index]]
        pe_ratio = data["pe_ratio"].iloc[0]

        # --- Ensure the Date column is datetime and set as index ---
        if "Date" in data.columns:
            data["Date"] = pd.to_datetime(data["Date"])
            data = data.set_index("Date")

        # --- Ensure index is datetime for safe comparisons ---
        data.index = pd.to_datetime(data.index, errors="coerce")

    # short and long-term moving average 
    data["MA_7"] = data["Close"].rolling(window=7).mean()
    data["MA_30"] = data["Close"].rolling(window=30).mean()
    data["MA_100"] = data["Close"].rolling(window=100).mean()
    
    # allan deviation
    data["numerator"] = data["Close"].diff()
    data["numerator"] = data["numerator"]**2
    data["numerator"] = data["numerator"].rolling(window = 7).mean()
    data["allan_var_rolling"] = 0.5 * data["numerator"]
    data["allan_dev_rolling"] = np.sqrt(data["allan_var_rolling"])
    #print(data.head())

    # only last 30 days
    #data = data.reset_index().rename(columns={"index": "Date"})
    #data = data.loc[(data.index >= "2025-6-01")]

   # Create figure and axes
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # --- Plot closing price and moving averages on primary axis ---
    ax1.plot(data['Close'], label='Close Price', linestyle='-')
    ax1.plot(data['MA_7'], label='7-Day MA', color='orange', linestyle='--')
    ax1.plot(data['MA_30'], label='30-Day MA', color='red', linestyle='--')
    ax1.plot(data['MA_100'], label='100-Day MA', color='blue', linestyle='--')
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Price (USD)", color='black')
    ax1.tick_params(axis='y', labelcolor='black')

    # Annotate P/E ratio on top-right
    ax1.text(
    x=data.index[-1],
    y=data['Close'].max(),
    s=f"P/E: {pe_ratio}",
    horizontalalignment='right',
    verticalalignment='top',
    fontsize=12,
    bbox=dict(facecolor='white', alpha=0.5, edgecolor='black')
    )

    # --- Plot Allan Deviation on secondary y-axis ---
    ax2 = ax1.twinx()
    ax2.plot(data['allan_dev_rolling'], label='7-Day Allan Dev', color='green', linestyle='--')
    ax2.set_ylabel("Allan Deviation", color='green')
    ax2.tick_params(axis='y', labelcolor='green')

    # Combine legends from both axes
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

    # Title and grid
    ax1.set_title(f"{tickers_array[stock_index]} Stock Price + Allan Deviation (Last 1 Year)")
    ax1.grid(True)

    plt.show()
    return fig, data  # <-- return the figure for storing in a list




# %%
#st_time = time.time()

for i in range(len(tickers_pick)):
    fig, data = print_stock_plot(tickers_pick, i, industry=False, indus_data=None)
    # data = print_stock_plot(i)[1]
    fig_list.append(fig)
    data_list.append(data)

#e_time = time.time()
#print(f"total time taken: {e_time - st_time:.2f} seconds")

# %%
# concat data
combined_data = pd.concat(data_list, ignore_index=False)
combined_data = combined_data.reset_index()
# print the first row
print(combined_data.iloc[[0]])

#################################################
#################################################
# Lesson:
# .iloc → integer-location based indexing
# .loc → label-based indexing (e.g., combined_data.loc['2025-10-01'] if Date is index)
#################################################
#################################################

# merge with the screener data 
## NOTE: THAT MERGING AUTO RESETS THE INDEX TO 0, 1, .. SO TRANSPORT DATE (INDEX) AS COL
combined_data = pd.merge(combined_data, screener, on = "ticker", how = "inner")
combined_data.iloc[[0], :] # first row
combined_data.iloc[:, [0]] # first column

# first date
combined_data.iloc[0, 0] 
# last date
combined_data.iloc[len(combined_data) - 1, 0]

#%%
################################################
################################################

# By the industry sector
 
# ##############################################
indus_array = np.array(screener["industry"], dtype = str)
indus = np.unique(indus_array)
screener.columns.get_loc("industry")
combined_data["Close"].mean()

combined_data["industry"].value_counts()

# Focus on bio sector
bio_sector = indus_df.iloc[1, 0]   # <-- the name of the industry (e.g., "Biotechnology")

# Filter combined_data by that industry
bio = combined_data[combined_data["industry"] == bio_sector]

# Get tickers within that sector
bio_ticker = np.unique(bio["ticker"])

# Ensure proper datetime index
bio["Date"] = pd.to_datetime(bio["Date"])
bio = bio.set_index("Date").sort_index()

# Plot
for i in range(2):
    print_stock_plot(bio_ticker, i, industry=True, indus_data=bio)


lucky = np.random.choice(len(bio_ticker), 10, replace=False)
bio_ticker[lucky]
# %%

