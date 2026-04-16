"""
绩效指标计算
============
量化评估策略的各维度表现：收益、风险、风险调整收益。

运行方式：python performance_metrics.py
"""

import numpy as np
import pandas as pd
from scipy import stats


class PerformanceMetrics:
    """
    策略绩效评估工具

    输入：日收益率序列（pd.Series）
    提供：全套量化绩效指标

    使用：
        pm = PerformanceMetrics(daily_returns)
        pm.full_report()
    """

    def __init__(self, returns: pd.Series, risk_free_rate: float = 0.02,
                 trading_days: int = 252):
        """
        参数：
            returns        : 日收益率序列
            risk_free_rate : 年化无风险利率（默认 2%）
            trading_days   : 年化交易日数（股票 252，加密 365）
        """
        self.returns = returns.dropna()
        self.rf = risk_free_rate
        self.N = trading_days
        self.rf_daily = (1 + risk_free_rate) ** (1 / trading_days) - 1

    # ---- 收益指标 ----

    def total_return(self) -> float:
        """总收益率"""
        return (1 + self.returns).prod() - 1

    def annual_return(self) -> float:
        """年化收益率（CAGR）"""
        n_years = len(self.returns) / self.N
        return (1 + self.total_return()) ** (1 / n_years) - 1

    def cumulative_returns(self) -> pd.Series:
        """累计净值曲线（从1开始）"""
        return (1 + self.returns).cumprod()

    # ---- 风险指标 ----

    def annual_volatility(self) -> float:
        """年化波动率（标准差）"""
        return self.returns.std() * np.sqrt(self.N)

    def downside_volatility(self) -> float:
        """下行波动率（只考虑亏损的波动）"""
        downside = self.returns[self.returns < self.rf_daily]
        return downside.std() * np.sqrt(self.N)

    def max_drawdown(self) -> float:
        """最大回撤（从历史最高点到最低点的最大跌幅）"""
        cum = self.cumulative_returns()
        peak = cum.cummax()
        drawdown = (cum - peak) / peak
        return drawdown.min()

    def max_drawdown_duration(self) -> int:
        """最大回撤持续时间（天数）"""
        cum = self.cumulative_returns()
        peak = cum.cummax()
        in_drawdown = (cum < peak)
        drawdown_groups = (in_drawdown != in_drawdown.shift()).cumsum()
        durations = in_drawdown.groupby(drawdown_groups).sum()
        return int(durations.max())

    def value_at_risk(self, confidence: float = 0.95) -> float:
        """
        历史 VaR（在险价值）
        在给定置信度下，最坏情况的损失
        例：95% VaR = 0.02 表示 5% 概率单日损失超过 2%
        """
        return float(np.percentile(self.returns, (1 - confidence) * 100))

    def expected_shortfall(self, confidence: float = 0.95) -> float:
        """
        CVaR / ES（条件在险价值）
        VaR 之外的平均损失（比 VaR 更保守）
        """
        var = self.value_at_risk(confidence)
        return self.returns[self.returns <= var].mean()

    # ---- 风险调整收益指标 ----

    def sharpe_ratio(self) -> float:
        """
        夏普比率 = (年化超额收益) / 年化波动率
        衡量每单位风险获得的超额收益
        > 1 良好，> 2 优秀，> 3 卓越
        """
        excess = self.returns - self.rf_daily
        if excess.std() == 0:
            return 0.0
        return (excess.mean() / excess.std()) * np.sqrt(self.N)

    def sortino_ratio(self) -> float:
        """
        Sortino 比率 = 超额收益 / 下行波动率
        比夏普更合理：只惩罚下行风险，不惩罚上行波动
        """
        excess_return = self.annual_return() - self.rf
        dv = self.downside_volatility()
        return excess_return / dv if dv > 0 else 0.0

    def calmar_ratio(self) -> float:
        """
        Calmar 比率 = 年化收益 / 最大回撤绝对值
        衡量每单位最大亏损获得的年化收益
        > 1 良好，> 3 优秀
        """
        mdd = abs(self.max_drawdown())
        return self.annual_return() / mdd if mdd > 0 else 0.0

    def information_ratio(self, benchmark_returns: pd.Series) -> float:
        """
        信息比率 = 超额收益均值 / 超额收益标准差（跟踪误差）
        衡量主动管理能力
        """
        active = self.returns - benchmark_returns.reindex(self.returns.index).dropna()
        if active.std() == 0:
            return 0.0
        return (active.mean() / active.std()) * np.sqrt(self.N)

    def omega_ratio(self, threshold: float = 0.0) -> float:
        """
        Omega 比率 = 收益超过阈值的概率加权 / 低于阈值的概率加权
        > 1 说明策略整体表现好
        """
        excess = self.returns - threshold / self.N
        gains = excess[excess > 0].sum()
        losses = abs(excess[excess < 0].sum())
        return gains / losses if losses > 0 else float('inf')

    # ---- 交易统计 ----

    def win_rate(self) -> float:
        """胜率：收益为正的交易天数占比"""
        non_zero = self.returns[self.returns != 0]
        return (non_zero > 0).sum() / len(non_zero) if len(non_zero) > 0 else 0.0

    def profit_factor(self) -> float:
        """盈亏比：总盈利 / 总亏损"""
        gains = self.returns[self.returns > 0].sum()
        losses = abs(self.returns[self.returns < 0].sum())
        return gains / losses if losses > 0 else float('inf')

    def avg_win_loss_ratio(self) -> float:
        """平均盈亏比：平均单次盈利 / 平均单次亏损"""
        avg_win = self.returns[self.returns > 0].mean()
        avg_loss = abs(self.returns[self.returns < 0].mean())
        return avg_win / avg_loss if avg_loss > 0 else float('inf')

    # ---- 完整报告 ----

    def full_report(self, benchmark_returns: pd.Series = None) -> dict:
        """打印并返回完整绩效报告"""
        metrics = {
            '总收益率': self.total_return(),
            '年化收益率(CAGR)': self.annual_return(),
            '年化波动率': self.annual_volatility(),
            '夏普比率': self.sharpe_ratio(),
            'Sortino比率': self.sortino_ratio(),
            '最大回撤': self.max_drawdown(),
            '最大回撤持续(天)': self.max_drawdown_duration(),
            'Calmar比率': self.calmar_ratio(),
            'VaR(95%)': self.value_at_risk(0.95),
            'CVaR(95%)': self.expected_shortfall(0.95),
            'Omega比率': self.omega_ratio(),
            '胜率': self.win_rate(),
            '盈亏比(总)': self.profit_factor(),
            '平均盈亏比': self.avg_win_loss_ratio(),
        }

        if benchmark_returns is not None:
            metrics['信息比率'] = self.information_ratio(benchmark_returns)

        print("\n" + "=" * 50)
        print("绩效指标完整报告")
        print("=" * 50)
        for name, value in metrics.items():
            if '率' in name or '回撤' in name or 'VaR' in name or 'CVaR' in name:
                if isinstance(value, float):
                    print(f"  {name:<18}: {value:.2%}")
                else:
                    print(f"  {name:<18}: {value}")
            else:
                if isinstance(value, float):
                    print(f"  {name:<18}: {value:.4f}")
                else:
                    print(f"  {name:<18}: {value}")
        print("=" * 50)

        return metrics


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '02_市场数据'))
    from fetch_data import get_price

    # 获取 SPY 数据作为演示
    spy = get_price('SPY', period='5y')
    returns = spy['Close'].pct_change().dropna()

    print("SPY 买入持有策略绩效（基准对比）：")
    pm = PerformanceMetrics(returns, risk_free_rate=0.02)
    metrics = pm.full_report()

    # 单独展示关键指标
    print(f"\n关键指标快速查询：")
    print(f"  夏普比率: {pm.sharpe_ratio():.2f}")
    print(f"  最大回撤: {pm.max_drawdown():.2%}")
    print(f"  VaR(95%): {pm.value_at_risk(0.95):.2%}  ← 95%置信度下最大单日亏损")
    print(f"  CVaR(95%): {pm.expected_shortfall(0.95):.2%} ← 最坏5%情况的平均损失")
