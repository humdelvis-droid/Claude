"""
量化投资基础：数学与统计学核心概念
====================================
运行方式：python math_stats_basics.py
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# ============================================================
# 1. 收益率计算
# ============================================================

def demo_returns():
    """收益率的两种计算方式"""
    prices = np.array([100, 102, 99, 105, 103, 108])

    # 简单收益率（算术收益率）
    simple_returns = np.diff(prices) / prices[:-1]

    # 对数收益率（几何收益率）—— 量化中更常用，因为可加性
    log_returns = np.diff(np.log(prices))

    print("=" * 50)
    print("1. 收益率计算")
    print("=" * 50)
    print(f"价格序列: {prices}")
    print(f"简单收益率: {np.round(simple_returns * 100, 2)}%")
    print(f"对数收益率: {np.round(log_returns * 100, 2)}%")
    print(f"\n关键区别：对数收益率具有时间可加性")
    print(f"5日总对数收益率 = {log_returns.sum():.4f} = ln({prices[-1]}/{prices[0]}) = {np.log(prices[-1]/prices[0]):.4f}")

    return log_returns


# ============================================================
# 2. 描述性统计
# ============================================================

def demo_descriptive_stats(returns):
    """描述收益率分布的核心统计量"""
    print("\n" + "=" * 50)
    print("2. 描述性统计")
    print("=" * 50)

    mean = np.mean(returns)
    std = np.std(returns, ddof=1)      # 样本标准差
    skew = stats.skew(returns)          # 偏度：>0右偏（收益肥尾），<0左偏（亏损肥尾）
    kurt = stats.kurtosis(returns)      # 超额峰度：>0比正态分布更尖峰厚尾

    print(f"均值 (Mean):       {mean:.4f}  → 平均每日收益率")
    print(f"标准差 (Std Dev):  {std:.4f}  → 波动率（风险代理）")
    print(f"偏度 (Skewness):   {skew:.4f}  → {'右偏(正)' if skew > 0 else '左偏(负)'}")
    print(f"峰度 (Kurtosis):   {kurt:.4f}  → {'厚尾(>0)' if kurt > 0 else '薄尾(<0)'}")

    # 年化指标（假设252个交易日）
    annual_return = mean * 252
    annual_vol = std * np.sqrt(252)
    sharpe = annual_return / annual_vol  # 假设无风险利率为0

    print(f"\n年化收益率: {annual_return:.2%}")
    print(f"年化波动率: {annual_vol:.2%}")
    print(f"夏普比率:   {sharpe:.2f}")


# ============================================================
# 3. 相关性与协方差
# ============================================================

def demo_correlation():
    """相关性：量化两个资产的线性关系"""
    print("\n" + "=" * 50)
    print("3. 相关性与协方差")
    print("=" * 50)

    np.random.seed(42)
    n = 100

    # 模拟两只股票的收益率
    stock_a = np.random.normal(0.001, 0.02, n)
    # stock_b 与 stock_a 有一定正相关
    stock_b = 0.6 * stock_a + 0.4 * np.random.normal(0.0005, 0.015, n)

    corr = np.corrcoef(stock_a, stock_b)[0, 1]
    cov = np.cov(stock_a, stock_b)[0, 1]

    print(f"相关系数 ρ = {corr:.4f}  →  {'强正相关' if corr > 0.7 else '中等相关' if corr > 0.3 else '弱相关'}")
    print(f"协方差 Cov = {cov:.6f}")
    print(f"\n组合意义：")
    print(f"  - ρ = 1.0 → 完全正相关，组合无分散化效果")
    print(f"  - ρ = 0.0 → 无关，最大分散化")
    print(f"  - ρ = -1.0 → 完全负相关，可完全对冲风险")
    print(f"\n两资产等权组合波动率：")
    vol_a = stock_a.std()
    vol_b = stock_b.std()
    portfolio_vol = np.sqrt(0.25 * vol_a**2 + 0.25 * vol_b**2 + 2 * 0.5 * 0.5 * cov)
    print(f"  单独 A 波动率: {vol_a:.4f}")
    print(f"  单独 B 波动率: {vol_b:.4f}")
    print(f"  组合波动率:    {portfolio_vol:.4f}  ← 小于单独持有！")

    return stock_a, stock_b


# ============================================================
# 4. 正态性检验
# ============================================================

def demo_normality_test():
    """金融收益率通常不是正态分布（厚尾现象）"""
    print("\n" + "=" * 50)
    print("4. 正态性检验")
    print("=" * 50)

    np.random.seed(42)
    # 真实金融数据往往呈厚尾分布（t 分布模拟）
    normal_data = np.random.normal(0, 1, 1000)
    fat_tail_data = np.random.standard_t(df=3, size=1000) * 0.6  # 自由度3，厚尾

    for name, data in [("正态分布数据", normal_data), ("厚尾分布数据(模拟真实股票)", fat_tail_data)]:
        stat, p_value = stats.jarque_bera(data)
        print(f"\n{name}:")
        print(f"  Jarque-Bera 统计量 = {stat:.2f}, p值 = {p_value:.4f}")
        print(f"  结论: {'不能拒绝正态分布假设' if p_value > 0.05 else '拒绝正态分布（存在偏度或厚尾）'}")
        print(f"  峰度 = {stats.kurtosis(data):.2f} (正态分布理论值=0)")


# ============================================================
# 5. 移动窗口统计（时序分析基础）
# ============================================================

def demo_rolling_stats():
    """滚动统计：量化中最常用的时序特征"""
    print("\n" + "=" * 50)
    print("5. 移动窗口统计")
    print("=" * 50)

    np.random.seed(42)
    # 模拟100天价格序列
    returns = np.random.normal(0.001, 0.02, 100)
    prices = 100 * np.exp(np.cumsum(returns))

    df = pd.DataFrame({'price': prices})
    df['ma_5'] = df['price'].rolling(5).mean()    # 5日均线
    df['ma_20'] = df['price'].rolling(20).mean()   # 20日均线
    df['vol_20'] = df['price'].pct_change().rolling(20).std() * np.sqrt(252)  # 20日年化波动率

    print("最近5行数据：")
    print(df.tail().round(4))
    print(f"\n关键应用：")
    print(f"  - 均线交叉：MA5 上穿 MA20 → 买入信号（金叉）")
    print(f"  - 布林带：价格 < MA20 - 2*std → 超卖信号")
    print(f"  - 滚动波动率：动态调整仓位大小")

    return df


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("量化投资数学统计基础\n")

    log_returns = demo_returns()
    demo_descriptive_stats(log_returns)
    stock_a, stock_b = demo_correlation()
    demo_normality_test()
    df = demo_rolling_stats()

    print("\n" + "=" * 50)
    print("基础知识学习完成！")
    print("下一步：运行 python_finance_tools.py")
    print("=" * 50)
