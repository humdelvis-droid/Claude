"""
简单回测引擎
============
一个从零构建的事件驱动回测框架，帮助你理解回测的核心机制。

关键概念：
- 手续费：每次交易的成本（通常 0.02%-0.1%）
- 滑点：实际成交价与理想价格的差异
- 资金管理：每次交易使用多少资金
- 止损/止盈：自动退出机制

运行方式：python backtest_engine.py
"""

import numpy as np
import pandas as pd
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '02_市场数据'))
from fetch_data import get_price
from performance_metrics import PerformanceMetrics


# ============================================================
# 核心回测引擎
# ============================================================

class Backtest:
    """
    简单向量化回测引擎

    参数：
        initial_capital : 初始资金（默认 100,000）
        commission      : 单边手续费率（默认 0.001 = 0.1%）
        slippage        : 滑点率（默认 0.0005 = 0.05%）
        position_size   : 每次交易仓位比例（默认 1.0 = 全仓）

    使用方式：
        bt = Backtest(initial_capital=100000)
        results = bt.run(df_with_signals)
        bt.report(results)
    """

    def __init__(self,
                 initial_capital: float = 100_000,
                 commission: float = 0.001,
                 slippage: float = 0.0005,
                 position_size: float = 1.0):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage
        self.position_size = position_size

    def run(self, df: pd.DataFrame,
            signal_col: str = 'signal',
            price_col: str = 'Close') -> pd.DataFrame:
        """
        运行回测

        输入 DataFrame 必须包含：
            - price_col  : 价格列（默认 'Close'）
            - signal_col : 信号列，值为 {1: 多, -1: 空, 0: 空仓}

        返回：详细的逐日回测结果
        """
        result = df[[price_col, signal_col]].copy()
        result.columns = ['price', 'signal']
        result['signal'] = result['signal'].fillna(0)

        # 交易成本：换手时收取手续费 + 滑点
        position = result['signal'].shift(1).fillna(0)
        trades = result['signal'].diff().abs()  # 换手次数

        # 价格调整（考虑滑点）
        adjusted_price = result['price'].copy()
        adjusted_price[trades > 0] *= (1 + self.slippage * np.sign(result['signal'].diff()[trades > 0]))

        # 收益计算
        result['position'] = position
        result['price_return'] = result['price'].pct_change()
        result['strategy_return'] = position * result['price_return']

        # 扣除交易成本（换手时）
        result['trade'] = trades
        result['cost'] = trades * (self.commission + self.slippage)
        result['net_return'] = result['strategy_return'] - result['cost']

        # 组合净值
        result['portfolio_value'] = self.initial_capital * (1 + result['net_return']).cumprod()
        result['cash'] = self.initial_capital - (
            result['portfolio_value'] * result['position'] * self.position_size
        )

        # 回撤
        peak = result['portfolio_value'].cummax()
        result['drawdown'] = (result['portfolio_value'] - peak) / peak

        return result

    def report(self, result: pd.DataFrame, benchmark: pd.Series = None):
        """打印回测报告"""
        ret = result['net_return'].dropna()
        metrics = PerformanceMetrics(ret)

        print("\n" + "=" * 55)
        print("回测报告")
        print("=" * 55)
        print(f"  回测期间:     {result.index[0].date()} ~ {result.index[-1].date()}")
        print(f"  总交易天数:   {len(result)}")
        print(f"  总交易次数:   {int(result['trade'].sum())}")
        print(f"  初始资金:     ¥{self.initial_capital:,.0f}")
        print(f"  最终净值:     ¥{result['portfolio_value'].iloc[-1]:,.0f}")
        print()
        print(f"  年化收益率:   {metrics.annual_return():.2%}")
        print(f"  年化波动率:   {metrics.annual_volatility():.2%}")
        print(f"  夏普比率:     {metrics.sharpe_ratio():.2f}")
        print(f"  Sortino比率:  {metrics.sortino_ratio():.2f}")
        print(f"  最大回撤:     {metrics.max_drawdown():.2%}")
        print(f"  Calmar比率:   {metrics.calmar_ratio():.2f}")
        win_rate = (ret > 0).sum() / (ret != 0).sum()
        print(f"  胜率:         {win_rate:.2%}")
        total_cost = result['cost'].sum() * self.initial_capital
        print(f"  总交易成本:   ¥{total_cost:,.0f}")

        if benchmark is not None:
            bench_ret = benchmark.pct_change().reindex(ret.index).dropna()
            alpha = metrics.annual_return() - bench_ret.mean() * 252
            print(f"\n  vs 基准:")
            print(f"  基准年化收益: {bench_ret.mean()*252:.2%}")
            print(f"  策略 Alpha:   {alpha:.2%}")

        print("=" * 55)

    def plot_results(self, result: pd.DataFrame, benchmark: pd.Series = None,
                     title: str = "回测结果", save_path: str = None):
        """可视化回测结果"""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1, 1]})
        fig.suptitle(title, fontsize=13)

        # 净值曲线
        ax1 = axes[0]
        norm_portfolio = result['portfolio_value'] / self.initial_capital
        ax1.plot(result.index, norm_portfolio, label='策略净值', color='blue', linewidth=1.5)
        if benchmark is not None:
            norm_bench = benchmark / benchmark.iloc[0]
            norm_bench = norm_bench.reindex(result.index).fillna(method='ffill')
            ax1.plot(result.index, norm_bench, label='基准（持有）',
                     color='gray', linewidth=1, linestyle='--')
        ax1.set_ylabel('净值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 回撤
        ax2 = axes[1]
        ax2.fill_between(result.index, result['drawdown'] * 100, 0,
                          alpha=0.7, color='red', label='回撤')
        ax2.set_ylabel('回撤 (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 仓位
        ax3 = axes[2]
        ax3.fill_between(result.index, result['position'], 0,
                          alpha=0.5, color='green', label='仓位')
        ax3.set_ylabel('仓位')
        ax3.set_ylim(-1.5, 1.5)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"图表已保存：{save_path}")
        plt.show()


# ============================================================
# 参数优化（网格搜索）
# ============================================================

def parameter_optimization(df_raw: pd.DataFrame,
                            fast_range: range,
                            slow_range: range,
                            metric: str = 'sharpe') -> pd.DataFrame:
    """
    双均线策略参数网格搜索

    警告：网格搜索存在过拟合风险！
    必须在样本外数据上验证最优参数。
    """
    from itertools import product

    results = []
    for fast, slow in product(fast_range, slow_range):
        if fast >= slow:
            continue

        df = df_raw.copy()
        df['MA_fast'] = df['Close'].rolling(fast).mean()
        df['MA_slow'] = df['Close'].rolling(slow).mean()
        df['signal'] = np.where(df['MA_fast'] > df['MA_slow'], 1, 0)

        bt = Backtest(initial_capital=100_000, commission=0.001, slippage=0.0005)
        result = bt.run(df.dropna())
        ret = result['net_return'].dropna()
        pm = PerformanceMetrics(ret)

        results.append({
            'fast': fast,
            'slow': slow,
            'annual_return': pm.annual_return(),
            'sharpe': pm.sharpe_ratio(),
            'max_drawdown': pm.max_drawdown(),
            'calmar': pm.calmar_ratio()
        })

    result_df = pd.DataFrame(results).sort_values(metric, ascending=False)
    print(f"\n参数优化结果（按 {metric} 排序，Top 10）：")
    print(result_df.head(10).round(4).to_string(index=False))
    return result_df


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    from performance_metrics import PerformanceMetrics

    # 获取数据并生成信号
    df = get_price('SPY', period='5y')

    # 双均线信号
    df['MA_fast'] = df['Close'].rolling(20).mean()
    df['MA_slow'] = df['Close'].rolling(60).mean()
    df['signal'] = np.where(df['MA_fast'] > df['MA_slow'], 1, 0)
    df = df.dropna()

    # 运行回测
    bt = Backtest(
        initial_capital=100_000,
        commission=0.001,    # 0.1% 手续费
        slippage=0.0005,     # 0.05% 滑点
        position_size=1.0    # 满仓
    )

    result = bt.run(df)
    bt.report(result, benchmark=df['Close'])

    # 可视化
    try:
        bt.plot_results(result, benchmark=df['Close'],
                        title='SPY 双均线策略(20/60)回测',
                        save_path='backtest_result.png')
    except Exception as e:
        print(f"绘图跳过: {e}")

    # 参数优化（小范围演示）
    print("\n运行参数优化（需要一些时间）...")
    opt_result = parameter_optimization(
        df_raw=df,
        fast_range=range(5, 30, 5),
        slow_range=range(20, 100, 10),
        metric='sharpe'
    )

    print("\n下一步：运行 05_风险管理/risk_management.py")
