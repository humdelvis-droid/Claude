"""
多因子策略
==========
核心思想：股票的超额收益可以由多个"因子"解释和预测。
经典因子（Fama-French 框架）：
  - 市场因子 (Beta)：系统性风险补偿
  - 规模因子 (SMB)：小盘股溢价
  - 价值因子 (HML)：价值股（低 P/B）溢价
  - 动量因子 (MOM)：过去赢家继续赢
  - 质量因子 (QMJ)：高盈利质量溢价
  - 低波动因子 (BAB)：低 Beta 溢价

本文件演示如何用 ETF 和指数模拟因子策略。
运行方式：python factor_strategy.py
"""

import numpy as np
import pandas as pd
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '02_市场数据'))
from fetch_data import get_price, get_prices_batch
from scipy import stats


# ============================================================
# 因子计算工具
# ============================================================

def calc_beta(stock_returns: pd.Series, market_returns: pd.Series,
              window: int = 252) -> pd.Series:
    """
    计算滚动 Beta（市场敏感度）
    Beta > 1：比市场波动更大（高风险高收益）
    Beta < 1：比市场波动更小（防御型）
    Beta < 0：与市场负相关（对冲工具）
    """
    cov = stock_returns.rolling(window).cov(market_returns)
    var = market_returns.rolling(window).var()
    return cov / var


def calc_momentum_factor(prices: pd.DataFrame,
                         lookback: int = 252,
                         skip: int = 21) -> pd.Series:
    """
    动量因子：过去 (lookback - skip) 日的累计收益率
    （跳过最近 skip 日，避免短期反转的干扰）
    """
    return prices.shift(skip) / prices.shift(lookback) - 1


def calc_volatility_factor(returns: pd.DataFrame, window: int = 63) -> pd.Series:
    """
    波动率因子：低波动因子做多低 vol，做空高 vol（BAB）
    """
    return returns.rolling(window).std() * np.sqrt(252)


def calc_rsi_factor(prices: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """RSI 因子（超卖信号）"""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
    return 100 - (100 / (1 + gain / loss))


# ============================================================
# 多因子评分模型
# ============================================================

class MultiFactorModel:
    """
    多因子选股模型

    流程：
    1. 计算每只股票的各因子值
    2. 对因子值截面排名（z-score 标准化）
    3. 加权合成综合得分
    4. 做多高分组，做空低分组
    5. 月度再平衡

    参数：
        factor_weights: 各因子权重字典
        n_quantiles   : 分组数量（默认 5 = 五分位）
        rebalance_freq: 再平衡频率
    """

    def __init__(self,
                 factor_weights: dict = None,
                 n_quantiles: int = 5,
                 rebalance_freq: str = 'ME'):
        self.factor_weights = factor_weights or {
            'momentum': 0.4,
            'low_vol': 0.3,
            'rsi_reversal': 0.3
        }
        self.n_quantiles = n_quantiles
        self.rebalance_freq = rebalance_freq

    def _zscore_cross_section(self, series: pd.Series) -> pd.Series:
        """截面 z-score 标准化（去除因子暴露的跨股票差异）"""
        mean = series.mean()
        std = series.std()
        if std == 0:
            return pd.Series(0, index=series.index)
        # Winsorize：截断极端值（±3 std）
        z = (series - mean) / std
        return z.clip(-3, 3)

    def compute_factor_scores(self, prices_df: pd.DataFrame,
                              date: pd.Timestamp) -> pd.Series:
        """
        在指定日期计算各资产的综合因子得分
        """
        idx = prices_df.index.get_loc(date)
        if idx < 252:
            return pd.Series(np.nan, index=prices_df.columns)

        # 截取历史数据
        hist_prices = prices_df.iloc[max(0, idx-300):idx+1]
        hist_returns = hist_prices.pct_change().dropna()

        scores = pd.DataFrame(index=prices_df.columns)

        # 因子 1：动量（过去 3-12 月，跳过最近 1 月）
        if 'momentum' in self.factor_weights:
            mom = hist_prices.iloc[-1] / hist_prices.iloc[max(0, -252)] - 1
            scores['momentum'] = self._zscore_cross_section(mom)

        # 因子 2：低波动（做多低 vol）
        if 'low_vol' in self.factor_weights:
            vol = hist_returns.tail(63).std() * np.sqrt(252)
            scores['low_vol'] = self._zscore_cross_section(-vol)  # 负号：低 vol = 高得分

        # 因子 3：RSI 反转（RSI 低 = 超卖 = 高得分）
        if 'rsi_reversal' in self.factor_weights:
            rsi = calc_rsi_factor(hist_prices, window=14).iloc[-1]
            scores['rsi_reversal'] = self._zscore_cross_section(-rsi)

        # 加权合成
        composite = pd.Series(0.0, index=prices_df.columns)
        for factor, weight in self.factor_weights.items():
            if factor in scores.columns:
                composite += weight * scores[factor]

        return composite

    def run(self, prices_df: pd.DataFrame) -> pd.DataFrame:
        """
        运行多因子策略回测

        返回：包含每日策略收益率的 DataFrame
        """
        returns = prices_df.pct_change()
        rebalance_dates = prices_df.resample(self.rebalance_freq).last().index

        current_weights = pd.Series(0.0, index=prices_df.columns)
        results = []

        for date in prices_df.index[252:]:
            # 再平衡日更新权重
            if date in rebalance_dates:
                scores = self.compute_factor_scores(prices_df, date)
                if scores.notna().any():
                    # 五分位分组
                    quantile_labels = pd.qcut(scores.rank(method='first'),
                                             q=self.n_quantiles,
                                             labels=False)
                    # 做多最高分组（Q5），等权持有
                    long_mask = quantile_labels == (self.n_quantiles - 1)
                    new_weights = pd.Series(0.0, index=prices_df.columns)
                    n_long = long_mask.sum()
                    if n_long > 0:
                        new_weights[long_mask] = 1.0 / n_long
                    current_weights = new_weights

            # 当日组合收益
            if date in returns.index:
                daily_ret = (returns.loc[date] * current_weights).sum()
                results.append({'date': date, 'return': daily_ret,
                                'n_holdings': (current_weights > 0).sum()})

        result_df = pd.DataFrame(results).set_index('date')
        return result_df

    def summary(self, result_df: pd.DataFrame, benchmark_returns: pd.Series = None):
        """打印因子策略绩效"""
        ret = result_df['return']
        print(f"\n多因子策略绩效报告")
        print(f"因子权重: {self.factor_weights}")
        print("-" * 50)
        print(f"  年化收益率:   {ret.mean()*252:.2%}")
        print(f"  年化波动率:   {ret.std()*np.sqrt(252):.2%}")
        sharpe = (ret.mean()*252) / (ret.std()*np.sqrt(252)) if ret.std() > 0 else 0
        print(f"  夏普比率:     {sharpe:.2f}")
        cum = (1 + ret).cumprod()
        print(f"  最大回撤:     {(cum/cum.cummax()-1).min():.2%}")
        print(f"  总收益:       {(1+ret).prod()-1:.2%}")
        print(f"  平均持仓数:   {result_df['n_holdings'].mean():.1f}")

        if benchmark_returns is not None:
            bench = benchmark_returns.reindex(ret.index).dropna()
            alpha = ret.mean()*252 - bench.mean()*252
            print(f"  超额收益(α):  {alpha:.2%}")


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    # 用行业 ETF 演示多因子轮动
    print("=" * 55)
    print("多因子策略演示（行业 ETF）")
    print("=" * 55)

    tickers = ['XLK', 'XLF', 'XLE', 'XLV', 'XLC', 'XLI', 'XLY', 'XLP', 'XLB', 'XLU']
    prices = get_prices_batch(tickers, period='5y')
    spy = get_price('SPY', period='5y')

    if not prices.empty:
        model = MultiFactorModel(
            factor_weights={'momentum': 0.4, 'low_vol': 0.3, 'rsi_reversal': 0.3},
            n_quantiles=3,   # 三分位：做多前1/3
            rebalance_freq='ME'
        )

        print("\n计算因子得分并回测（这可能需要几秒钟）...")
        result = model.run(prices)

        bench_ret = spy['Close'].pct_change().reindex(result.index)
        model.summary(result, benchmark_returns=bench_ret)

        # 展示最新因子得分
        latest_date = prices.index[-1]
        latest_scores = model.compute_factor_scores(prices, latest_date)
        if latest_scores.notna().any():
            print(f"\n{latest_date.date()} 最新因子得分排名：")
            print(latest_scores.sort_values(ascending=False).round(3).to_string())

    print("\n下一步：运行 04_回测框架/backtest_engine.py")
