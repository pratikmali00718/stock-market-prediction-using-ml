import os

# Define basic configuration settings for the stock prediction platform

# Ticker symbol to train and predict on
DEFAULT_TICKER = "AAPL"

# Date ranges for historical data
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"

# Machine Learning Hyperparameters
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Features configuration
TECHNICAL_INDICATORS = ["SMA_20", "SMA_50", "RSI_14", "MACD_12_26_9", "BBL_20_2.0", "BBU_20_2.0"]

# API Keys (Placeholders)
# Replace with actual keys if required
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "your_news_api_key_here")
TWITTER_BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN", "your_twitter_token_here")
