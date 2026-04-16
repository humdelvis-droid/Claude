"""
量化投资基础：Python 金融工具库使用指南
==========================================
核心库：pandas, numpy, yfinance, matplotlib
运行方式：python python_finance_tools.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# ============================================================
# 1. 用 yfinance 获取真实市场数据
# ============================================================

def get_price_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    获取股票历史价格数据

    参数：
        ticker: 股票代码（美股如 'AAPL'，A股需加后缀如 '600519.SS'）
        period: 时间范围（'1mo', '3mo', '6mo', '1y', '2y', '5y'）

    返回：包含 OHLCV 数据的 DataFrame
    """
    print(f"正在获取 {ticker} 数据...")
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    df.index = df.index.tz_localize(None)  # 去除时区信息，便于处理
    print(f"获取成功：{len(df)} 条数据，从 {df.index[0].date()} 到 {df.index[-1].date()}")
    return df


def get_multiple_stocks(tickers: list, period: str = "1y") -> pd.DataFrame:
    """
    同时获取多只股票的收盘价（便于组合分析）

    返回：以日期为索引，各股票收盘价为列的 DataFrame
    """
    data = {}
    for ticker in tickers:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        hist.index = hist.index.tz_localize(None)
        data[ticker] = hist['Close']

    df = pd.DataFrame(data).dropna()
    print(f"获取 {len(tickers)} 只股票数据，共 {len(df)} 个交易日")
    return df


# ============================================================
# 2. 技术指标计算（不依赖外部库的纯 pandas 实现）
# ============================================================

def calc_sma(prices: pd.Series, window: int) -> pd.Series:
    """简单移动平均 (Simple Moving Average)"""
    return prices.rolling(window=window).mean()


def calc_ema(prices: pd.Series, span: int) -> pd.Series:
    """指数移动平均 (Exponential Moving Average)，近期数据权重更大"""
    return prices.ewm(span=span, adjust=False).mean()


def calc_bollinger_bands(prices: pd.Series, window: int = 20, num_std: float = 2.0):
    """
    布林带 (Bollinger Bands)
    返回：(中轨, 上轨, 下轨)
    信号：价格触及下轨 → 超卖（潜在买入），触及上轨 → 超买（潜在卖出）
    """
    middle = calc_sma(prices, window)
    std = prices.rolling(window=window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return middle, upper, lower


def calc_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """
    相对强弱指数 (RSI)
    范围：0-100
    信号：RSI < 30 → 超卖，RSI > 70 → 超买
    """
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calc_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """
    MACD 指标 (Moving Average Convergence Divergence)
    返回：(MACD线, 信号线, 柱状图)
    信号：MACD线上穿信号线 → 买入（金叉），下穿 → 卖出（死叉）
    """
    ema_fast = calc_ema(prices, fast)
    ema_slow = calc_ema(prices, slow)
    macd_line = ema_fast - ema_slow
    signal_line = calc_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def calc_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    平均真实波幅 (ATR) - 衡量价格波动范围
    用途：动态止损、仓位管理
    """
    high, low, close = df['High'], df['Low'], df['Close']
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return true_range.rolling(window=window).mean()


# ============================================================
# 3. 数据处理常用操作
# ============================================================

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """一次性添加常用技术指标"""
    prices = df['Close']

    df['SMA_20'] = calc_sma(prices, 20)
    df['SMA_60'] = calc_sma(prices, 60)
    df['EMA_12'] = calc_ema(prices, 12)
    df['BB_mid'], df['BB_upper'], df['BB_lower'] = calc_bollinger_bands(prices)
    df['RSI_14'] = calc_rsi(prices, 14)
    df['MACD'], df['MACD_signal'], df['MACD_hist'] = calc_macd(prices)
    df['ATR_14'] = calc_atr(df)

    # 收益率
    df['Return'] = prices.pct_change()
    df['Log_Return'] = np.log(prices / prices.shift(1))

    # 成交量指标
    df['Volume_MA20'] = df['Volume'].rolling(20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA20']

    return df


# ============================================================
# 4. 可视化：K线图 + 指标
# ============================================================

def plot_technical_analysis(df: pd.DataFrame, ticker: str):
    """绘制技术分析图表"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                              gridspec_kw={'height_ratios': [3, 1, 1]})
    fig.suptitle(f'{ticker} 技术分析', fontsize=14, fontweight='bold')

    # --- 价格图 + 布林带 ---
    ax1 = axes[0]
    ax1.plot(df.index, df['Close'], label='收盘价', color='black', linewidth=1)
    ax1.plot(df.index, df['BB_upper'], '--', color='red', alpha=0.6, label='布林上轨')
    ax1.plot(df.index, df['BB_mid'], '--', color='orange', alpha=0.6, label='布林中轨')
    ax1.plot(df.index, df['BB_lower'], '--', color='green', alpha=0.6, label='布林下轨')
    ax1.fill_between(df.index, df['BB_upper'], df['BB_lower'], alpha=0.05, color='blue')
    ax1.set_ylabel('价格')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)

    # --- RSI ---
    ax2 = axes[1]
    ax2.plot(df.index, df['RSI_14'], color='purple', linewidth=1)
    ax2.axhline(70, color='red', linestyle='--', alpha=0.6, label='超买(70)')
    ax2.axhline(30, color='green', linestyle='--', alpha=0.6, label='超卖(30)')
    ax2.fill_between(df.index, df['RSI_14'], 70,
                     where=df['RSI_14'] >= 70, alpha=0.3, color='red')
    ax2.fill_between(df.index, df['RSI_14'], 30,
                     where=df['RSI_14'] <= 30, alpha=0.3, color='green')
    ax2.set_ylim(0, 100)
    ax2.set_ylabel('RSI(14)')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)

    # --- MACD ---
    ax3 = axes[2]
    ax3.plot(df.index, df['MACD'], label='MACD', color='blue', linewidth=1)
    ax3.plot(df.index, df['MACD_signal'], label='信号线', color='orange', linewidth=1)
    colors = df['MACD_hist'].apply(lambda x: 'red' if x >= 0 else 'green')
    ax3.bar(df.index, df['MACD_hist'], color=colors, alpha=0.6, label='柱状图')
    ax3.axhline(0, color='black', linewidth=0.5)
    ax3.set_ylabel('MACD')
    ax3.legend(loc='upper left', fontsize=8)
    ax3.grid(True, alpha=0.3)

    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{ticker}_technical_analysis.png', dpi=150, bbox_inches='tight')
    print(f"图表已保存：{ticker}_technical_analysis.png")
    plt.show()


# ============================================================
# 主程序：完整演示
# ============================================================

if __name__ == "__main__":
    # 使用苹果股票做演示
    TICKER = "AAPL"

    # 1. 获取数据
    df = get_price_data(TICKER, period="1y")
    print(f"\n数据结构：\n{df.head()}")

    # 2. 添加技术指标
    df = add_indicators(df)
    print(f"\n添加指标后的列：{list(df.columns)}")

    # 3. 基本统计
    returns = df['Log_Return'].dropna()
    print(f"\n收益率统计：")
    print(f"  年化收益率: {returns.mean() * 252:.2%}")
    print(f"  年化波动率: {returns.std() * np.sqrt(252):.2%}")
    print(f"  夏普比率:   {(returns.mean() * 252) / (returns.std() * np.sqrt(252)):.2f}")

    # 4. 可视化（如果在支持图形的环境中）
    try:
        plot_technical_analysis(df.dropna(), TICKER)
    except Exception as e:
        print(f"绘图跳过（无图形界面）: {e}")

    # 5. 多股票对比
    tickers = ['AAPL', 'MSFT', 'GOOGL']
    prices = get_multiple_stocks(tickers, period="1y")
    # 归一化到起始日期 = 1，便于对比表现
    normalized = prices / prices.iloc[0]
    print(f"\n各股票相对基准日表现（最近5日）：")
    print((normalized.tail() * 100 - 100).round(2).astype(str) + '%')
