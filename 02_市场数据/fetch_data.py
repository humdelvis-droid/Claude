"""
市场数据获取：从多个来源获取股票/期货/加密货币数据
====================================================
支持：美股、A股（需特殊后缀）、ETF、加密货币
运行方式：python fetch_data.py
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os


# ============================================================
# 核心函数：get_price（这就是你要找的！）
# ============================================================

def get_price(ticker: str,
              start: str = None,
              end: str = None,
              period: str = "1y",
              interval: str = "1d") -> pd.DataFrame:
    """
    获取资产历史价格数据（核心函数）

    参数：
        ticker   : 股票代码
                   美股：'AAPL', 'MSFT', 'SPY'
                   A股：'600519.SS'（上交所）, '000858.SZ'（深交所）
                   港股：'0700.HK'
                   加密：'BTC-USD', 'ETH-USD'
                   期货：'GC=F'(黄金), 'CL=F'(原油)
        start    : 开始日期，格式 'YYYY-MM-DD'（与 period 二选一）
        end      : 结束日期，格式 'YYYY-MM-DD'
        period   : 时间范围，start/end 未指定时使用
                   可选：'1d','5d','1mo','3mo','6mo','1y','2y','5y','10y','ytd','max'
        interval : 数据频率
                   可选：'1m','2m','5m','15m','30m','60m','90m','1h','1d','5d','1wk','1mo','3mo'
                   注意：分钟级数据最多获取 60 天历史

    返回：
        DataFrame 包含列：Open, High, Low, Close, Volume（+ 复权后的 Dividends, Stock Splits）

    示例：
        df = get_price('AAPL', start='2023-01-01', end='2024-01-01')
        df = get_price('600519.SS', period='2y')         # 茅台
        df = get_price('BTC-USD', period='6mo')           # 比特币
        df = get_price('SPY', interval='1h', period='5d') # 小时数据
    """
    try:
        if start and end:
            df = yf.download(ticker, start=start, end=end, interval=interval,
                             progress=False, auto_adjust=True)
        else:
            df = yf.download(ticker, period=period, interval=interval,
                             progress=False, auto_adjust=True)

        if df.empty:
            print(f"警告：未获取到 {ticker} 的数据，请检查股票代码")
            return pd.DataFrame()

        # 处理 MultiIndex（yfinance 新版本返回多层列索引）
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # 去除时区，统一为 naive datetime
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df.index.name = 'Date'
        print(f"[OK] {ticker}: {len(df)} 条 {interval} 数据  "
              f"({df.index[0].strftime('%Y-%m-%d')} ~ {df.index[-1].strftime('%Y-%m-%d')})")
        return df

    except Exception as e:
        print(f"[ERROR] 获取 {ticker} 失败: {e}")
        return pd.DataFrame()


def get_prices_batch(tickers: list, period: str = "1y") -> pd.DataFrame:
    """
    批量获取多只股票收盘价（用于组合分析）

    返回：以 Date 为索引，各股票代码为列的 DataFrame
    """
    all_close = {}
    for ticker in tickers:
        df = get_price(ticker, period=period)
        if not df.empty:
            all_close[ticker] = df['Close']
        time.sleep(0.1)  # 避免请求过于频繁

    result = pd.DataFrame(all_close).dropna()
    print(f"\n组合数据：{len(tickers)} 只股票，{len(result)} 个交易日")
    return result


# ============================================================
# 数据质量检查
# ============================================================

def check_data_quality(df: pd.DataFrame, ticker: str = ""):
    """检查数据质量：缺失值、异常值、数据连续性"""
    print(f"\n{'='*40}")
    print(f"数据质量报告 {ticker}")
    print(f"{'='*40}")
    print(f"数据行数:     {len(df)}")
    print(f"时间范围:     {df.index[0].date()} ~ {df.index[-1].date()}")
    print(f"缺失值统计:")
    print(df.isnull().sum().to_string(header=False))

    # 检测价格异常（单日涨跌幅超过20%）
    if 'Close' in df.columns:
        daily_ret = df['Close'].pct_change()
        extreme = daily_ret[daily_ret.abs() > 0.20]
        if len(extreme) > 0:
            print(f"\n异常涨跌日（>20%）：")
            print(extreme)
        else:
            print(f"\n无异常涨跌日（>20%）")

    # 检测交易日缺失（工作日缺口）
    date_diff = pd.Series(df.index).diff().dt.days.dropna()
    long_gaps = date_diff[date_diff > 5]
    if len(long_gaps) > 0:
        print(f"\n发现 {len(long_gaps)} 处超过5天的数据缺口（可能是节假日）")


# ============================================================
# 数据存储：本地缓存
# ============================================================

def save_data(df: pd.DataFrame, ticker: str, data_dir: str = "./data"):
    """保存数据到本地 CSV"""
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, f"{ticker.replace('/', '_')}.csv")
    df.to_csv(filepath)
    print(f"数据已保存：{filepath}")


def load_data(ticker: str, data_dir: str = "./data") -> pd.DataFrame:
    """从本地 CSV 加载数据"""
    filepath = os.path.join(data_dir, f"{ticker.replace('/', '_')}.csv")
    if os.path.exists(filepath):
        df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
        print(f"从本地加载：{filepath}（{len(df)} 条）")
        return df
    else:
        print(f"本地无缓存，重新下载...")
        return get_price(ticker)


# ============================================================
# 主程序演示
# ============================================================

if __name__ == "__main__":

    # 1. 获取单只股票
    print("1. 获取苹果公司 (AAPL) 1年数据")
    aapl = get_price('AAPL', period='1y')
    if not aapl.empty:
        print(aapl[['Open', 'High', 'Low', 'Close', 'Volume']].tail())

    # 2. 指定日期范围
    print("\n2. 指定日期范围获取数据")
    spy = get_price('SPY', start='2023-01-01', end='2024-01-01')

    # 3. 获取 A 股数据（茅台）
    print("\n3. 获取 A 股数据（贵州茅台 600519）")
    moutai = get_price('600519.SS', period='1y')

    # 4. 获取加密货币
    print("\n4. 获取比特币数据")
    btc = get_price('BTC-USD', period='6mo')

    # 5. 数据质量检查
    if not aapl.empty:
        check_data_quality(aapl, 'AAPL')

    # 6. 批量获取组合数据
    print("\n5. 批量获取科技股组合")
    tech_stocks = ['AAPL', 'MSFT', 'GOOGL', 'META', 'NVDA']
    portfolio_prices = get_prices_batch(tech_stocks, period='1y')
    if not portfolio_prices.empty:
        # 计算相关系数矩阵
        returns = portfolio_prices.pct_change().dropna()
        print("\n科技股收益率相关矩阵：")
        print(returns.corr().round(3))

    print("\n数据获取完成！下一步：运行 data_analysis.py")
