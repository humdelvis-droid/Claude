"""
风险管理：量化投资的核心防线
==============================
"先求不败，再求胜" —— 风险管理比选股更重要。

涵盖：
1. 仓位管理（Kelly 公式、固定比例、波动率目标）
2. 止损机制（固定止损、ATR 止损、跟踪止损）
3. 组合风险（VaR、相关性、集中度）
4. 风险预算（风险平价）

运行方式：python risk_management.py
"""

import numpy as np
import pandas as pd
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '02_市场数据'))
from fetch_data import get_price, get_prices_batch


# ============================================================
# 1. 仓位管理
# ============================================================

class PositionSizer:
    """各种仓位计算方法"""

    @staticmethod
    def kelly_criterion(win_rate: float, win_loss_ratio: float,
                        fraction: float = 0.25) -> float:
        """
        Kelly 公式：最优理论仓位

        f* = (p * b - q) / b
        其中：p = 胜率，q = 败率，b = 盈亏比

        参数：
            win_rate      : 胜率（0-1）
            win_loss_ratio: 平均盈亏比
            fraction      : Kelly 分数（通常用半 Kelly = 0.5，更保守）

        示例：
            胜率60%，盈亏比1.5 → Kelly = (0.6*1.5 - 0.4) / 1.5 = 33%
        """
        p = win_rate
        q = 1 - win_rate
        b = win_loss_ratio
        kelly = (p * b - q) / b
        return max(0, kelly * fraction)  # 不允许负仓位（不允许做空）

    @staticmethod
    def fixed_fractional(capital: float, risk_per_trade: float,
                          stop_loss_pct: float) -> float:
        """
        固定比例止损仓位计算

        每次只愿意亏损资金的 risk_per_trade%，
        根据止损距离反推可以买多少股。

        参数：
            capital        : 总资金
            risk_per_trade : 每笔交易愿意亏损的比例（如 0.02 = 2%）
            stop_loss_pct  : 止损距离（价格跌多少%触发止损，如 0.05 = 5%）

        返回：仓位比例（0-1）
        """
        risk_amount = capital * risk_per_trade
        # 如果价格下跌 stop_loss_pct，持有 position_size 的仓位将亏损 risk_amount
        position_size = risk_per_trade / stop_loss_pct
        return min(1.0, position_size)

    @staticmethod
    def volatility_targeting(returns: pd.Series, target_vol: float = 0.15,
                              lookback: int = 20) -> float:
        """
        波动率目标仓位

        动态调整仓位，使组合保持固定年化波动率。
        波动率高时降低仓位，波动率低时提高仓位。

        参数：
            returns    : 收益率序列
            target_vol : 目标年化波动率（默认 15%）
            lookback   : 计算波动率的窗口

        返回：当前应持有的仓位比例
        """
        current_vol = returns.tail(lookback).std() * np.sqrt(252)
        if current_vol == 0:
            return 1.0
        position = target_vol / current_vol
        return min(2.0, max(0.0, position))  # 限制在 0-200% 之间

    @staticmethod
    def atr_position_size(capital: float, price: float, atr: float,
                           risk_pct: float = 0.01, atr_multiplier: float = 2.0) -> int:
        """
        ATR 仓位计算（期货/外汇常用）

        每笔交易风险 = 资金 * risk_pct
        止损距离 = ATR * atr_multiplier
        股数 = 风险金额 / 止损距离

        返回：可以购买的股数
        """
        risk_amount = capital * risk_pct
        stop_distance = atr * atr_multiplier
        shares = risk_amount / stop_distance
        return max(0, int(shares))


# ============================================================
# 2. 止损机制
# ============================================================

class StopLoss:
    """止损策略"""

    @staticmethod
    def fixed_stop(entry_price: float, stop_pct: float, direction: int = 1) -> float:
        """
        固定止损价格

        参数：
            entry_price : 入场价格
            stop_pct    : 止损百分比（如 0.05 = 5%）
            direction   : 1=多头，-1=空头
        """
        if direction == 1:  # 多头：价格下跌触发
            return entry_price * (1 - stop_pct)
        else:               # 空头：价格上涨触发
            return entry_price * (1 + stop_pct)

    @staticmethod
    def trailing_stop(prices: pd.Series, trail_pct: float = 0.1,
                      direction: int = 1) -> pd.Series:
        """
        跟踪止损（移动止损）

        多头：止损价 = 历史最高价 * (1 - trail_pct)
        随着价格上涨，止损价也上移，锁定利润。
        """
        if direction == 1:
            running_max = prices.cummax()
            return running_max * (1 - trail_pct)
        else:
            running_min = prices.cummin()
            return running_min * (1 + trail_pct)

    @staticmethod
    def atr_stop(prices: pd.DataFrame, atr_multiplier: float = 2.0,
                 atr_window: int = 14) -> pd.Series:
        """
        ATR 动态止损

        止损距离 = ATR * multiplier
        ATR 大时止损宽，ATR 小时止损窄，自适应市场波动
        """
        high, low, close = prices['High'], prices['Low'], prices['Close']
        prev_close = close.shift(1)
        tr = pd.concat([high - low,
                         (high - prev_close).abs(),
                         (low - prev_close).abs()], axis=1).max(axis=1)
        atr = tr.rolling(atr_window).mean()
        return close - atr_multiplier * atr  # 多头止损线


# ============================================================
# 3. 组合风险管理
# ============================================================

class PortfolioRiskManager:
    """组合风险评估与控制"""

    def __init__(self, returns_df: pd.DataFrame):
        """
        参数：
            returns_df : 各资产日收益率 DataFrame（列=资产，行=日期）
        """
        self.returns = returns_df.dropna()
        self.cov_matrix = self.returns.cov() * 252  # 年化协方差矩阵
        self.n_assets = len(returns_df.columns)

    def portfolio_var(self, weights: np.ndarray, confidence: float = 0.95) -> float:
        """
        历史 VaR（在险价值）

        参数：
            weights    : 权重数组（长度 = 资产数）
            confidence : 置信度（默认 95%）
        """
        portfolio_returns = self.returns @ weights
        return float(np.percentile(portfolio_returns, (1 - confidence) * 100))

    def portfolio_volatility(self, weights: np.ndarray) -> float:
        """年化组合波动率"""
        return float(np.sqrt(weights @ self.cov_matrix.values @ weights))

    def marginal_contribution_to_risk(self, weights: np.ndarray) -> pd.Series:
        """
        风险边际贡献（MCR）
        每个资产对组合总风险的贡献度
        """
        weights = np.array(weights)
        total_vol = self.portfolio_volatility(weights)
        if total_vol == 0:
            return pd.Series(0, index=self.returns.columns)
        mcr = (self.cov_matrix.values @ weights) / total_vol
        return pd.Series(mcr, index=self.returns.columns)

    def risk_contribution(self, weights: np.ndarray) -> pd.Series:
        """
        风险贡献（RC）= 权重 * 边际风险贡献
        用于检查是否过于集中于某一资产的风险
        """
        weights = np.array(weights)
        mcr = self.marginal_contribution_to_risk(weights)
        rc = weights * mcr
        return pd.Series(rc.values, index=self.returns.columns)

    def risk_parity_weights(self) -> np.ndarray:
        """
        风险平价权重（Equal Risk Contribution）

        使每个资产的风险贡献相等，
        不是平均分配资金，而是平均分配风险。
        """
        from scipy.optimize import minimize

        n = self.n_assets
        initial_weights = np.ones(n) / n

        def objective(weights):
            weights = np.array(weights)
            rc = self.risk_contribution(weights)
            # 最小化风险贡献的方差（使各资产风险贡献趋于相等）
            return np.sum((rc - rc.mean()) ** 2)

        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0.01, 0.5)] * n  # 每个资产 1%-50%

        result = minimize(objective, initial_weights,
                          method='SLSQP', bounds=bounds, constraints=constraints,
                          options={'ftol': 1e-12, 'maxiter': 1000})

        return result.x

    def concentration_report(self, weights: np.ndarray):
        """集中度报告"""
        weights = np.array(weights)
        total_vol = self.portfolio_volatility(weights)
        rc = self.risk_contribution(weights)
        rc_pct = rc / total_vol

        print("\n组合风险贡献分析：")
        print(f"{'资产':<10} {'权重':>8} {'风险贡献':>10} {'贡献占比':>10}")
        print("-" * 42)
        for asset, w, rc_val, rc_p in zip(self.returns.columns, weights, rc, rc_pct):
            print(f"{asset:<10} {w:>8.1%} {rc_val:>10.4f} {rc_p:>10.1%}")
        print(f"{'合计':<10} {weights.sum():>8.1%} {rc.sum():>10.4f} {rc_pct.sum():>10.1%}")
        print(f"\n组合年化波动率: {total_vol:.2%}")


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("=" * 55)
    print("风险管理演示")
    print("=" * 55)

    # 1. Kelly 公式
    print("\n1. Kelly 公式仓位计算")
    print("-" * 40)
    for win_rate, ratio in [(0.55, 1.2), (0.60, 1.5), (0.65, 2.0)]:
        full_kelly = PositionSizer.kelly_criterion(win_rate, ratio, fraction=1.0)
        half_kelly = PositionSizer.kelly_criterion(win_rate, ratio, fraction=0.5)
        print(f"  胜率={win_rate:.0%}, 盈亏比={ratio}  →  "
              f"满Kelly={full_kelly:.1%},  半Kelly={half_kelly:.1%}")

    # 2. 固定比例止损仓位
    print("\n2. 固定比例止损仓位")
    print("-" * 40)
    capital = 100_000
    for risk_pct, stop_pct in [(0.01, 0.03), (0.02, 0.05), (0.01, 0.10)]:
        pos = PositionSizer.fixed_fractional(capital, risk_pct, stop_pct)
        print(f"  资金={capital:,}, 愿意亏{risk_pct:.0%}, 止损{stop_pct:.0%}  →  仓位={pos:.1%}")

    # 3. 波动率目标仓位（动态调整）
    print("\n3. 波动率目标仓位")
    print("-" * 40)
    spy = get_price('SPY', period='2y')
    spy_returns = spy['Close'].pct_change().dropna()

    for target in [0.10, 0.15, 0.20]:
        pos = PositionSizer.volatility_targeting(spy_returns, target_vol=target)
        current_vol = spy_returns.tail(20).std() * np.sqrt(252)
        print(f"  目标波动率={target:.0%}, 当前波动率={current_vol:.1%}  →  仓位={pos:.1%}")

    # 4. 止损价格计算
    print("\n4. 止损价格示例（入场价 = $150）")
    print("-" * 40)
    entry = 150.0
    for stop_pct in [0.03, 0.05, 0.10]:
        stop_price = StopLoss.fixed_stop(entry, stop_pct, direction=1)
        print(f"  止损={stop_pct:.0%}  →  止损价格=${stop_price:.2f}  (最大亏损${entry-stop_price:.2f})")

    # 5. 组合风险分析
    print("\n5. 多资产组合风险分析")
    print("-" * 40)
    tickers = ['SPY', 'QQQ', 'GLD', 'TLT', 'VNQ']
    prices = get_prices_batch(tickers, period='3y')

    if not prices.empty:
        returns_df = prices.pct_change().dropna()
        pm = PortfolioRiskManager(returns_df)

        # 等权组合
        equal_weights = np.ones(len(tickers)) / len(tickers)
        print("\n等权组合风险分析：")
        pm.concentration_report(equal_weights)

        # 风险平价权重
        print("\n计算风险平价权重...")
        rp_weights = pm.risk_parity_weights()
        print("\n风险平价组合：")
        for ticker, w in zip(tickers, rp_weights):
            print(f"  {ticker}: {w:.1%}")
        pm.concentration_report(rp_weights)

        # VaR 对比
        print(f"\nVaR(95%) 对比：")
        eq_var = pm.portfolio_var(equal_weights, 0.95)
        rp_var = pm.portfolio_var(rp_weights, 0.95)
        print(f"  等权组合 VaR(95%): {eq_var:.2%}")
        print(f"  风险平价 VaR(95%): {rp_var:.2%}")

    print("\n学习完成！建议路径：")
    print("1. 跑通所有示例代码")
    print("2. 用不同股票/参数测试")
    print("3. 尝试组合多个策略")
    print("4. 关注样本外表现（最重要！）")
