"""
市场数据探索与可视化分析
=========================
运行方式：python data_analysis.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from fetch_data import get_price, get_prices_batch


# ============================================================
# 1. 收益率分布分析
# ============================================================

def analyze_return_distribution(df: pd.DataFrame, ticker: str):
    """分析收益率分布特征"""
    from scipy import stats

    returns = df['Close'].pct_change().dropna()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f'{ticker} 收益率分布分析', fontsize=12)

    # 直方图 vs 正态分布
    ax1 = axes[0]
    ax1.hist(returns, bins=50, density=True, alpha=0.7, color='steelblue', label='实际分布')
    x = np.linspace(returns.min(), returns.max(), 100)
    ax1.plot(x, stats.norm.pdf(x, returns.mean(), returns.std()),
             'r-', linewidth=2, label='正态分布')
    ax1.set_title('收益率分布（与正态分布对比）')
    ax1.set_xlabel('日收益率')
    ax1.legend()

    # QQ 图
    ax2 = axes[1]
    stats.probplot(returns, dist="norm", plot=ax2)
    ax2.set_title('Q-Q 图（偏离直线越多=越不正态）')

    plt.tight_layout()
    plt.savefig(f'{ticker}_return_dist.png', dpi=120, bbox_inches='tight')

    # 统计摘要
    print(f"\n{ticker} 收益率统计：")
    print(f"  年化收益: {returns.mean()*252:.2%}")
    print(f"  年化波动: {returns.std()*np.sqrt(252):.2%}")
    print(f"  偏度: {stats.skew(returns):.3f}（负 = 左尾重，亏损极端情况多）")
    print(f"  峰度: {stats.kurtosis(returns):.3f}（正 = 厚尾，极端事件概率高于正态）")
    print(f"  最大单日涨幅: {returns.max():.2%}")
    print(f"  最大单日跌幅: {returns.min():.2%}")

    return returns


# ============================================================
# 2. 累计收益曲线
# ============================================================

def plot_cumulative_returns(prices_df: pd.DataFrame, title: str = "累计收益率对比"):
    """绘制多资产累计收益率"""
    returns = prices_df.pct_change().dropna()
    cum_returns = (1 + returns).cumprod() - 1

    fig, ax = plt.subplots(figsize=(12, 5))
    for col in cum_returns.columns:
        ax.plot(cum_returns.index, cum_returns[col] * 100, label=col, linewidth=1.5)

    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_title(title, fontsize=12)
    ax.set_ylabel('累计收益率 (%)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('cumulative_returns.png', dpi=120, bbox_inches='tight')
    print("累计收益率图已保存：cumulative_returns.png")


# ============================================================
# 3. 滚动绩效指标
# ============================================================

def rolling_performance(df: pd.DataFrame, window: int = 60):
    """计算滚动夏普比率和波动率"""
    returns = df['Close'].pct_change().dropna()

    rolling_vol = returns.rolling(window).std() * np.sqrt(252)
    rolling_ret = returns.rolling(window).mean() * 252
    rolling_sharpe = rolling_ret / rolling_vol

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(rolling_vol.index, rolling_vol * 100, color='red', linewidth=1)
    axes[0].set_ylabel(f'{window}日滚动年化波动率 (%)')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(rolling_sharpe.index, rolling_sharpe, color='blue', linewidth=1)
    axes[1].axhline(0, color='black', linewidth=0.5)
    axes[1].axhline(1, color='green', linestyle='--', alpha=0.6, label='Sharpe=1')
    axes[1].set_ylabel(f'{window}日滚动夏普比率')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'{window}日滚动绩效指标', fontsize=12)
    plt.tight_layout()
    plt.savefig('rolling_performance.png', dpi=120, bbox_inches='tight')

    return rolling_vol, rolling_sharpe


# ============================================================
# 4. 相关性热力图
# ============================================================

def plot_correlation_heatmap(prices_df: pd.DataFrame):
    """相关性热力图：用于组合构建和风险管理"""
    returns = prices_df.pct_change().dropna()
    corr = returns.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr, cmap='RdYlGn', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax)

    tickers = corr.columns.tolist()
    ax.set_xticks(range(len(tickers)))
    ax.set_yticks(range(len(tickers)))
    ax.set_xticklabels(tickers, rotation=45)
    ax.set_yticklabels(tickers)

    # 在每个格子里显示数值
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            ax.text(j, i, f'{corr.iloc[i, j]:.2f}',
                    ha='center', va='center', fontsize=8,
                    color='black' if abs(corr.iloc[i, j]) < 0.7 else 'white')

    ax.set_title('资产收益率相关性热力图')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=120, bbox_inches='tight')
    print("相关性热力图已保存：correlation_heatmap.png")


# ============================================================
# 5. 季节性分析
# ============================================================

def seasonality_analysis(df: pd.DataFrame, ticker: str):
    """月份季节性：分析哪个月份收益率最好"""
    returns = df['Close'].pct_change().dropna()
    returns.index = pd.DatetimeIndex(returns.index)

    monthly_ret = returns.groupby(returns.index.month).mean() * 100
    month_names = ['Jan','Feb','Mar','Apr','May','Jun',
                   'Jul','Aug','Sep','Oct','Nov','Dec']

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ['green' if x > 0 else 'red' for x in monthly_ret.values]
    ax.bar(range(1, 13), monthly_ret.values, color=colors, alpha=0.7)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_title(f'{ticker} 月度季节性（历史平均日收益率）')
    ax.set_ylabel('平均日收益率 (%)')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{ticker}_seasonality.png', dpi=120, bbox_inches='tight')

    print(f"\n{ticker} 月份表现排名：")
    ranked = monthly_ret.sort_values(ascending=False)
    for month, ret in ranked.items():
        print(f"  {month_names[month-1]:>3}: {ret:+.3f}%")


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    # 获取数据
    tickers = ['SPY', 'QQQ', 'GLD', 'TLT']  # 股票、科技、黄金、债券
    print("获取多资产数据用于分析...")
    prices = get_prices_batch(tickers, period='2y')

    if not prices.empty:
        # 1. 收益率分布
        spy_df = get_price('SPY', period='2y')
        analyze_return_distribution(spy_df, 'SPY')

        # 2. 累计收益对比
        plot_cumulative_returns(prices, "SPY vs QQQ vs GLD vs TLT 累计收益")

        # 3. 相关性热力图
        plot_correlation_heatmap(prices)

        # 4. 滚动绩效
        rolling_performance(spy_df, window=60)

        # 5. 季节性分析
        seasonality_analysis(spy_df, 'SPY')

        print("\n分析完成！下一步：03_策略开发/mean_reversion.py")
