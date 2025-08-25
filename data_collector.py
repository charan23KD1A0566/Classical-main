"""
Data collection and preprocessing for Nifty 50 market prediction.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from utils import validate_data_quality  # make sure you have this module

class Nifty50DataCollector:
    """
    Collects and preprocesses Nifty 50 market data from Yahoo Finance.
    """
    def __init__(self, symbol: str = "^NSEI"):
        self.symbol = symbol
        self.data = None
        self.ticker = yf.Ticker(symbol)

    def fetch_data(self, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Fetch Nifty 50 data from Yahoo Finance.
        Args:
            start_date: '2015-01-01'
            end_date: '2025-08-01'
        """
        try:
            if start_date and end_date:
                self.data = self.ticker.history(start=start_date, end=end_date)
            else:
                self.data = self.ticker.history(period="10y")

            self._clean_data()
            return self.data

        except Exception as e:
            print(f"Error fetching data: {e}")
            return None

    def fetch_data_for_year(self, year: int) -> pd.DataFrame:
        """
        Fetch data for a specific year.
        """
        start_date = f"{year}-01-01"
        end_date = f"{year}-12-31"
        return self.fetch_data(start_date=start_date, end_date=end_date)

    def _clean_data(self):
        """
        Basic cleaning: remove NAs, duplicates, keep essential columns.
        """
        if self.data is None:
            return

        self.data = self.data.dropna()
        self.data = self.data[~self.data.index.duplicated(keep='first')]
        self.data = self.data.sort_index()
        essential_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        self.data = self.data[[col for col in essential_columns if col in self.data.columns]]

    def get_data_info(self) -> dict:
        if self.data is None:
            return {"error": "No data"}
        return {
            "symbol": self.symbol,
            "rows": len(self.data),
            "date_range": f"{self.data.index.min()} to {self.data.index.max()}",
            "columns": list(self.data.columns),
        }

# -----------------------------
# Helper functions for dashboard
# -----------------------------

def collect_sample_data(year: int = None) -> pd.DataFrame:
    """
    Collect sample Nifty 50 data.
    If year is specified, fetch data for that year.
    """
    collector = Nifty50DataCollector()
    if year:
        data = collector.fetch_data_for_year(year)
    else:
        data = collector.fetch_data()

    if data is not None:
        quality_report = validate_data_quality(data)
        print("\nData Quality Report:")
        for key, value in quality_report.items():
            print(f"  {key}: {value}")

    return data

def get_market_summary() -> dict:
    """
    Returns current market summary for Nifty 50.
    """
    try:
        ticker = yf.Ticker("^NSEI")
        info = ticker.info
        recent_data = ticker.history(period="1mo")

        summary = {
            'current_price': recent_data['Close'].iloc[-1],
            'previous_close': recent_data['Close'].iloc[-2],
            'daily_change': recent_data['Close'].iloc[-1] - recent_data['Close'].iloc[-2],
            'daily_change_pct': ((recent_data['Close'].iloc[-1] / recent_data['Close'].iloc[-2]) - 1) * 100,
            'volume': recent_data['Volume'].iloc[-1],
            'high_52w': info.get('fiftyTwoWeekHigh', 'N/A'),
            'low_52w': info.get('fiftyTwoWeekLow', 'N/A'),
            'market_cap': info.get('marketCap', 'N/A'),
            'pe_ratio': info.get('trailingPE', 'N/A')
        }
        return summary
    except Exception as e:
        print(f"Error getting market summary: {e}")
        return {}