"""
均值回归策略
============
核心思想：价格围绕长期均值波动，偏离过多时会"回归"到均值。

典型策略：
1. 布林带突破策略（Bollinger Band Mean Reversion）
2. RSI 均值回归策略
3. 配对交易（Pairs Trading）

运行方式：python mean_reversion.py
"""

import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '02_市场数据'))
from fetch_data import get_price, get_prices_batch
from scipy import stats


# ============================================================
# 策略 1：布林带均值回归
# ============================================================

class BollingerBandStrategy:
    """
    布林带均值回归策略

    逻辑：
    - 价格跌破下轨（超卖）→ 买入
    - 价格触及中轨（均线）→ 平仓
    - 价格突破上轨（超买）→ 卖空（可选）

    参数：
        window   : 布林带窗口期（默认20日）
        num_std  : 标准差倍数（默认2.0）
    """

    def __init__(self, window: int = 20, num_std: float = 2.0):
        self.window = window
        self.num_std = num_std

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """生成交易信号"""
        result = df[['Close']].copy()
        prices = result['Close']

        # 计算布林带
        result['BB_mid'] = prices.rolling(self.window).mean()
        result['BB_std'] = prices.rolling(self.window).std()
        result['BB_upper'] = result['BB_mid'] + self.num_std * result['BB_std']
        result['BB_lower'] = result['BB_mid'] - self.num_std * result['BB_std']

        # 计算 %B 指标（位置在布林带中的百分比）
        result['pct_B'] = (prices - result['BB_lower']) / (result['BB_upper'] - result['BB_lower'])

        # 生成信号：+1 买入，-1 卖空，0 持有
        result['signal'] = 0
        result.loc[result['pct_B'] < 0, 'signal'] = 1   # 低于下轨 → 买入
        result.loc[result['pct_B'] > 1, 'signal'] = -1  # 高于上轨 → 卖空

        # 实际持仓（信号触发后持有直到回归均线）
        position = 0
        positions = []
        for i, row in result.iterrows():
            if row['signal'] == 1:
                position = 1   # 开多
            elif row['signal'] == -1:
                position = -1  # 开空
            elif position == 1 and row['Close'] >= row['BB_mid']:
                position = 0   # 多头平仓
            elif position == -1 and row['Close'] <= row['BB_mid']:
                position = 0   # 空头平仓
            positions.append(position)

        result['position'] = positions
        result['strategy_return'] = result['position'].shift(1) * result['Close'].pct_change()

        return result.dropna()

    def summary(self, result: pd.DataFrame):
        """打印策略绩效摘要"""
        ret = result['strategy_return']
        benchmark = result['Close'].pct_change().dropna()

        print(f"\n布林带均值回归策略 (window={self.window}, std={self.num_std})")
        print("-" * 45)
        print(f"  年化收益率:     {ret.mean()*252:.2%}")
        print(f"  年化波动率:     {ret.std()*np.sqrt(252):.2%}")
        sharpe = (ret.mean()*252) / (ret.std()*np.sqrt(252))
        print(f"  夏普比率:       {sharpe:.2f}")

        cum_ret = (1 + ret).cumprod()
        drawdown = (cum_ret / cum_ret.cummax() - 1)
        print(f"  最大回撤:       {drawdown.min():.2%}")
        print(f"  买卖基准对比:   策略 {(1+ret).prod()-1:.2%} vs 持有 {(1+benchmark).prod()-1:.2%}")


# ============================================================
# 策略 2：RSI 均值回归
# ============================================================

class RSIMeanReversionStrategy:
    """
    RSI 均值回归策略

    逻辑：
    - RSI < 30（超卖）→ 买入
    - RSI > 70（超买）→ 卖出/做空
    """

    def __init__(self, rsi_period: int = 14, oversold: float = 30, overbought: float = 70):
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought

    def _calc_rsi(self, prices: pd.Series) -> pd.Series:
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.rsi_period).mean()
        return 100 - (100 / (1 + gain / loss))

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df[['Close']].copy()
        result['RSI'] = self._calc_rsi(result['Close'])

        position = 0
        positions = []
        for _, row in result.iterrows():
            if row['RSI'] < self.oversold:
                position = 1
            elif row['RSI'] > self.overbought:
                position = -1
            elif position == 1 and row['RSI'] > 50:
                position = 0  # RSI 回到中性区平仓
            elif position == -1 and row['RSI'] < 50:
                position = 0
            positions.append(position)

        result['position'] = positions
        result['strategy_return'] = result['position'].shift(1) * result['Close'].pct_change()

        return result.dropna()


# ============================================================
# 策略 3：配对交易（统计套利）
# ============================================================

class PairsTradingStrategy:
    """
    配对交易策略（统计套利）

    核心思想：两个高度相关的资产，其价格比率（价差）在历史上保持稳定。
    当价差偏离均值超过一定阈值时，做多低估资产、做空高估资产。

    参数：
        lookback  : 用于计算均值和标准差的历史窗口（天）
        entry_z   : 开仓 z-score 阈值（默认 2.0）
        exit_z    : 平仓 z-score 阈值（默认 0.5）
    """

    def __init__(self, lookback: int = 60, entry_z: float = 2.0, exit_z: float = 0.5):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

    def check_cointegration(self, price_a: pd.Series, price_b: pd.Series) -> dict:
        """协整检验：两个资产是否具有长期均衡关系"""
        from statsmodels.tsa.stattools import coint
        score, p_value, _ = coint(price_a, price_b)
        hedge_ratio = np.polyfit(price_b, price_a, 1)[0]

        print(f"协整检验结果：")
        print(f"  p值 = {p_value:.4f}  {'✓ 通过协整检验' if p_value < 0.05 else '✗ 不满足协整关系'}")
        print(f"  对冲比率 = {hedge_ratio:.4f}")

        return {'p_value': p_value, 'hedge_ratio': hedge_ratio,
                'cointegrated': p_value < 0.05}

    def generate_signals(self, price_a: pd.Series, price_b: pd.Series,
                         hedge_ratio: float = None) -> pd.DataFrame:
        """生成配对交易信号"""
        if hedge_ratio is None:
            hedge_ratio = np.polyfit(price_b, price_a, 1)[0]

        # 计算价差（spread）
        spread = price_a - hedge_ratio * price_b

        # 滚动标准化：z-score
        rolling_mean = spread.rolling(self.lookback).mean()
        rolling_std = spread.rolling(self.lookback).std()
        z_score = (spread - rolling_mean) / rolling_std

        result = pd.DataFrame({
            'price_a': price_a,
            'price_b': price_b,
            'spread': spread,
            'z_score': z_score
        })

        # 信号：z > entry_z → 价差高估（做空A，做多B）
        #        z < -entry_z → 价差低估（做多A，做空B）
        position = 0
        positions = []
        for z in z_score:
            if np.isnan(z):
                positions.append(0)
                continue
            if z > self.entry_z:
                position = -1   # 做空价差（空A多B）
            elif z < -self.entry_z:
                position = 1    # 做多价差（多A空B）
            elif abs(z) < self.exit_z:
                position = 0    # 平仓
            positions.append(position)

        result['position'] = positions

        # 策略收益 = 持有价差的收益
        spread_return = spread.pct_change()
        result['strategy_return'] = result['position'].shift(1) * spread_return

        return result.dropna()


# ============================================================
# 主程序演示
# ============================================================

if __name__ == "__main__":
    # 获取数据
    aapl = get_price('AAPL', period='2y')

    print("=" * 50)
    print("策略 1：布林带均值回归")
    print("=" * 50)
    bb_strategy = BollingerBandStrategy(window=20, num_std=2.0)
    bb_result = bb_strategy.generate_signals(aapl)
    bb_strategy.summary(bb_result)

    print("\n" + "=" * 50)
    print("策略 2：RSI 均值回归")
    print("=" * 50)
    rsi_strategy = RSIMeanReversionStrategy(rsi_period=14, oversold=30, overbought=70)
    rsi_result = rsi_strategy.generate_signals(aapl)
    ret = rsi_result['strategy_return']
    print(f"年化收益率: {ret.mean()*252:.2%}")
    print(f"夏普比率:   {(ret.mean()*252)/(ret.std()*np.sqrt(252)):.2f}")

    print("\n" + "=" * 50)
    print("策略 3：配对交易（AAPL vs MSFT）")
    print("=" * 50)
    prices = get_prices_batch(['AAPL', 'MSFT'], period='3y')
    if not prices.empty:
        pt_strategy = PairsTradingStrategy(lookback=60, entry_z=2.0, exit_z=0.5)
        coint_result = pt_strategy.check_cointegration(prices['AAPL'], prices['MSFT'])
        if coint_result['cointegrated']:
            pt_result = pt_strategy.generate_signals(
                prices['AAPL'], prices['MSFT'],
                hedge_ratio=coint_result['hedge_ratio']
            )
            ret = pt_result['strategy_return']
            print(f"\n配对策略年化收益率: {ret.mean()*252:.2%}")
            print(f"配对策略夏普比率:   {(ret.mean()*252)/(ret.std()*np.sqrt(252)):.2f}")

    print("\n下一步：运行 momentum.py")
