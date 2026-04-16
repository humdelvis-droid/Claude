"""
动量策略
========
核心思想：过去表现好的资产在未来一段时间内继续表现好（趋势持续性）。

策略类型：
1. 时序动量（Time-Series Momentum）：单一资产的过去收益预测未来
2. 截面动量（Cross-sectional Momentum）：多资产排名，买强卖弱
3. 双均线交叉（Moving Average Crossover）：最经典的趋势跟踪信号

运行方式：python momentum.py
"""

import numpy as np
import pandas as pd
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '02_市场数据'))
from fetch_data import get_price, get_prices_batch


# ============================================================
# 策略 1：双均线交叉（黄金交叉/死亡交叉）
# ============================================================

class MovingAverageCrossStrategy:
    """
    双均线交叉策略

    逻辑：
    - 短期均线上穿长期均线（金叉）→ 买入
    - 短期均线下穿长期均线（死叉）→ 卖出/做空

    参数：
        fast_window : 短期均线窗口（默认 20 日）
        slow_window : 长期均线窗口（默认 60 日）
        use_ema     : 使用指数均线（EMA）还是简单均线（SMA）
    """

    def __init__(self, fast_window: int = 20, slow_window: int = 60, use_ema: bool = True):
        assert fast_window < slow_window, "快线窗口必须小于慢线窗口"
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.use_ema = use_ema

    def _calc_ma(self, prices: pd.Series, window: int) -> pd.Series:
        if self.use_ema:
            return prices.ewm(span=window, adjust=False).mean()
        return prices.rolling(window).mean()

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df[['Close']].copy()
        prices = result['Close']

        result['MA_fast'] = self._calc_ma(prices, self.fast_window)
        result['MA_slow'] = self._calc_ma(prices, self.slow_window)

        # 信号：快线 > 慢线 → 多头，快线 < 慢线 → 空头/空仓
        result['signal'] = np.where(result['MA_fast'] > result['MA_slow'], 1, 0)

        # 换手次数
        result['trade'] = result['signal'].diff().abs()

        result['daily_return'] = prices.pct_change()
        result['strategy_return'] = result['signal'].shift(1) * result['daily_return']

        return result.dropna()

    def summary(self, result: pd.DataFrame, ticker: str = ""):
        ret = result['strategy_return']
        buy_hold = result['daily_return']
        n_trades = int(result['trade'].sum())

        print(f"\n双均线交叉策略 ({self.fast_window}/{self.slow_window} {'EMA' if self.use_ema else 'SMA'}) {ticker}")
        print("-" * 50)
        print(f"  总交易次数:   {n_trades}")
        print(f"  年化收益率:   {ret.mean()*252:.2%}")
        print(f"  年化波动率:   {ret.std()*np.sqrt(252):.2%}")
        sharpe = (ret.mean()*252) / (ret.std()*np.sqrt(252)) if ret.std() > 0 else 0
        print(f"  夏普比率:     {sharpe:.2f}")
        cum_ret = (1 + ret).cumprod()
        dd = (cum_ret / cum_ret.cummax() - 1).min()
        print(f"  最大回撤:     {dd:.2%}")
        total_strat = (1 + ret).prod() - 1
        total_bh = (1 + buy_hold).prod() - 1
        print(f"  策略总收益:   {total_strat:.2%}  vs  持有 {total_bh:.2%}")


# ============================================================
# 策略 2：时序动量（TSMOM）
# ============================================================

class TimeSeriesMomentumStrategy:
    """
    时序动量策略

    逻辑：过去 N 个月收益为正 → 做多；为负 → 做空（或空仓）

    参数：
        lookback  : 动量计算窗口（交易日，默认 252 = 1年）
        skip_days : 跳过最近 N 天（规避短期反转，默认 21 = 1月）
    """

    def __init__(self, lookback: int = 252, skip_days: int = 21):
        self.lookback = lookback
        self.skip_days = skip_days

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df[['Close']].copy()
        prices = result['Close']

        # 动量信号：跳过最近1月，看过去1年的收益
        past_return = prices.shift(self.skip_days) / prices.shift(self.lookback) - 1

        result['momentum'] = past_return
        result['signal'] = np.sign(past_return)  # +1 或 -1
        result['daily_return'] = prices.pct_change()
        result['strategy_return'] = result['signal'].shift(1) * result['daily_return']

        return result.dropna()


# ============================================================
# 策略 3：截面动量（多资产选股）
# ============================================================

class CrossSectionalMomentumStrategy:
    """
    截面动量策略（多资产轮动）

    逻辑：
    1. 每月计算各资产过去 N 日的收益率
    2. 对资产排名，做多前 K 名（强势资产），做空后 K 名（弱势资产）
    3. 每月再平衡

    参数：
        lookback      : 动量计算窗口（交易日，默认 63 = 3月）
        n_long        : 做多资产数量
        n_short       : 做空资产数量（0 = 仅做多）
        rebalance_freq: 再平衡频率（'ME'=月末, 'W'=周，'QE'=季末）
    """

    def __init__(self, lookback: int = 63, n_long: int = 3,
                 n_short: int = 0, rebalance_freq: str = 'ME'):
        self.lookback = lookback
        self.n_long = n_long
        self.n_short = n_short
        self.rebalance_freq = rebalance_freq

    def run(self, prices_df: pd.DataFrame) -> pd.Series:
        """
        运行截面动量策略

        返回：策略日收益率序列
        """
        returns = prices_df.pct_change()
        tickers = prices_df.columns.tolist()

        # 确定再平衡日期
        rebalance_dates = prices_df.resample(self.rebalance_freq).last().index

        portfolio_returns = []
        current_weights = pd.Series(0.0, index=tickers)

        for date in prices_df.index[self.lookback:]:
            # 在再平衡日更新权重
            if date in rebalance_dates:
                # 计算过去 lookback 日的动量
                start_date = prices_df.index[prices_df.index.get_loc(date) - self.lookback]
                period_returns = (prices_df.loc[date] / prices_df.loc[start_date] - 1)
                ranked = period_returns.rank(ascending=True)

                new_weights = pd.Series(0.0, index=tickers)
                # 做多前 n_long 名
                long_tickers = ranked.nlargest(self.n_long).index
                new_weights[long_tickers] = 1.0 / self.n_long
                # 做空后 n_short 名
                if self.n_short > 0:
                    short_tickers = ranked.nsmallest(self.n_short).index
                    new_weights[short_tickers] = -1.0 / self.n_short

                current_weights = new_weights

            # 计算当日组合收益
            if date in returns.index:
                daily_ret = (returns.loc[date] * current_weights).sum()
                portfolio_returns.append((date, daily_ret))

        result = pd.DataFrame(portfolio_returns, columns=['Date', 'return']).set_index('Date')
        return result['return']

    def summary(self, returns: pd.Series):
        ret = returns.dropna()
        print(f"\n截面动量策略 (lookback={self.lookback}日, 多{self.n_long}空{self.n_short})")
        print("-" * 50)
        print(f"  年化收益率: {ret.mean()*252:.2%}")
        print(f"  年化波动率: {ret.std()*np.sqrt(252):.2%}")
        sharpe = (ret.mean()*252) / (ret.std()*np.sqrt(252)) if ret.std() > 0 else 0
        print(f"  夏普比率:   {sharpe:.2f}")
        cum = (1 + ret).cumprod()
        print(f"  最大回撤:   {(cum/cum.cummax()-1).min():.2%}")
        print(f"  总收益:     {(1+ret).prod()-1:.2%}")


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    # 策略 1：双均线交叉
    print("=" * 55)
    print("策略 1：双均线交叉")
    print("=" * 55)
    spy = get_price('SPY', period='5y')
    ma_strategy = MovingAverageCrossStrategy(fast_window=20, slow_window=60, use_ema=True)
    ma_result = ma_strategy.generate_signals(spy)
    ma_strategy.summary(ma_result, 'SPY')

    # 策略 2：时序动量
    print("\n" + "=" * 55)
    print("策略 2：时序动量（TSMOM）")
    print("=" * 55)
    tsmom = TimeSeriesMomentumStrategy(lookback=252, skip_days=21)
    tsmom_result = tsmom.generate_signals(spy)
    ret = tsmom_result['strategy_return']
    print(f"年化收益率: {ret.mean()*252:.2%}")
    sharpe = (ret.mean()*252) / (ret.std()*np.sqrt(252))
    print(f"夏普比率:   {sharpe:.2f}")

    # 策略 3：截面动量（多资产轮动）
    print("\n" + "=" * 55)
    print("策略 3：截面动量（行业 ETF 轮动）")
    print("=" * 55)
    sector_etfs = ['XLK', 'XLF', 'XLE', 'XLV', 'XLC', 'XLI', 'XLY', 'XLP']
    prices = get_prices_batch(sector_etfs, period='5y')
    if not prices.empty:
        cs_momentum = CrossSectionalMomentumStrategy(
            lookback=63, n_long=3, n_short=0, rebalance_freq='ME'
        )
        cs_returns = cs_momentum.run(prices)
        cs_momentum.summary(cs_returns)

    print("\n下一步：运行 factor_strategy.py")
