"""
Alan TW Strategy Market Regime
多空轉折模型（現行，情境二「買 和/或、賣 或/或」）作為 0050 的進出場策略。

分數與買賣規則與 strategy_class/market_regime_model.py 完全相同（直接呼叫同一模組，
不重算，與 alan_dashboard/pages/market_regime.py 共用）：0050 自身還原 K 線計分
（DMI 門檻 41/26/21），現貨檔數差（台灣50 + 中型100）與選擇權 P/C（台指選擇權當月／遠月）
與儀表板共用，技術面為 3 日線／OSC／KD 同向。
門檻常數見該模組的 SCORE_BUY/SCORE_SELL/BREADTH_BUY/BREADTH_SELL/PCR_TRADE。

訊號為收盤資料，次一交易日進場／出場，成交價為還原股價前一日收盤（AdjustTWMarketInfo），
與其他 Alan 策略一致；單一標的 100% 部位，不設單檔上限。回測驗證見 toy_example/test_alan_market_regime_etf.py
與 docs/20260926_market_regime_etf_backtest.md、docs/20261205_market_regime_and_or_0050.md。
"""

import pandas as pd
from finlab import data
from finlab.backtest import sim

from .market_regime_model import (
    TOP_N, compute_components, listed_common_stocks, ma_direction_breadth, top_n_membership,
    trade_signals, txo_put_call_ratio,
)
from .alan_tw_strategy_base import AdjustTWMarketInfo


class AlanTWStrategyMarketRegime:
    """多空轉折模型 × 0050（現行情境二規則）。"""

    TICKER = '0050'
    DMI = (41, 26, 21)  # ETF 門檻，同儀表板 0050（TAIEX 為 35/21/18）
    START_DATE = '2017-12-31'
    FEE_RATIO = 0.001425
    TAX_RATIO = 0.001  # ETF 證交稅 0.1%（個股 0.3%）

    def __init__(self):
        self.report = None
        self.position = None
        self.components = None
        self.signals = None

    def get_strategy_name(self):
        return 'AlanTWStrategyMarketRegime'

    def _load_data(self):
        adj = {k: data.get(f'etl:adj_{k}') for k in ('open', 'high', 'low', 'close')}
        # 以全市場 adj_close 最新一筆的日期當「最新交易日」基準：0050 自己的 OHLC 若那天缺值，
        # 直接 .dropna() 會悄悄退回前一個完整的日子，讓下面的新鮮度檢查形同虛設
        # （檢查的對象本身就是舊資料），所以先對齊這個基準檢查完整性，缺值就中止。
        latest = adj['close'].index[-1]
        ohlc = pd.DataFrame({k: v[self.TICKER] for k, v in adj.items()})
        if ohlc.reindex([latest]).isna().any(axis=None):
            raise RuntimeError(
                f"{latest.date()}（全市場最新資料日）的 0050 OHLC 尚未更新完整，"
                "暫停產生訊號以避免用舊資料下單"
            )
        ohlc = ohlc.dropna()

        # top_n_membership 用市值資料自己的日期索引算季度審核時程：市值資料若落後，
        # 審核的生效日還沒出現在它的索引裡，那次審核會被整個跳過、現貨名單停在上一季，
        # 算出來的現貨檔數差不是 NaN（不會被上面的新鮮度檢查擋下來），只是用了舊名單，
        # 所以另外檢查市值資料本身是否跟得上最新交易日。
        market_value = data.get('etl:market_value')
        if market_value.index[-1] < latest:
            raise RuntimeError(
                f"{latest.date()}（全市場最新資料日）的市值資料（etl:market_value）落後到 "
                f"{market_value.index[-1].date()}，季度審核可能被跳過，暫停產生訊號"
            )

        universe = listed_common_stocks(data.get('security_categories'))
        membership = top_n_membership(market_value, universe, n=TOP_N)
        breadth = ma_direction_breadth(adj['close'], membership)

        pcr = txo_put_call_ratio(data.get('tw_taifex_option_liquidity').query("symbol == 'TXO'"))
        return ohlc, breadth, pcr

    def _check_latest_session_complete(self, ohlc, breadth, pcr):
        """確保最新交易日（= 今天）的現貨檔數差與選擇權 P/C 都已更新，否則中止。

        這兩項缺值在回測的歷史期間是正常的（現貨名單從 2007 年第一次審核才開始、
        選擇權 P/C 從 2025-09-25 才有資料，見 market_regime_model），
        compute_components／trade_signals 把缺值當 0 分、不影響已經發生的歷史訊號。
        但最新一個交易日理論上兩者都該有值；若還是缺值，通常是上游資料源落後（例如
        選擇權未沖銷部位還沒更新），這時把分數當 0 算等於悄悄稀釋掉該維度（可能原本
        該是負分、足以擋掉買進），拿去同步實倉會下錯單，所以直接中止、不產生訊號。
        """
        last = ohlc.index[-1]
        missing = []
        if pd.isna(breadth.reindex([last]).iloc[0]):
            missing.append('現貨檔數差（成分股或市值資料未更新）')
        near, far = pcr['near_pcr'].reindex([last]).iloc[0], pcr['far_pcr'].reindex([last]).iloc[0]
        if pd.isna(near) or pd.isna(far):
            missing.append('選擇權 P/C（台指選擇權未沖銷部位未更新）')
        if missing:
            raise RuntimeError(
                f"{last.date()}（最新交易日）的{'、'.join(missing)}尚未更新，"
                "暫停產生訊號以避免用不完整資料下單"
            )

    def run_strategy(self):
        """執行策略回測／算出目前部位，回傳 finlab 回測報告物件。"""
        print(f"🚀 開始運行策略 {self.get_strategy_name()}...")

        ohlc, breadth, pcr = self._load_data()
        self._check_latest_session_complete(ohlc, breadth, pcr)
        self.components = compute_components(ohlc, *self.DMI, breadth_diff=breadth, pcr=pcr)
        self.signals = trade_signals(self.components)

        holding = self.signals['holding'].loc[self.START_DATE:]
        self.position = pd.DataFrame({self.TICKER: holding})

        print("🔄 執行回測...")
        self.report = sim(
            self.position, resample=None, upload=False, market=AdjustTWMarketInfo(),
            fee_ratio=self.FEE_RATIO, tax_ratio=self.TAX_RATIO,
        )
        self._print_metrics()
        return self.report

    def _print_metrics(self):
        if self.report is None:
            print("報告物件為空，請先運行策略")
            return
        metrics = self.report.get_metrics()
        print("=" * 50)
        print(f"策略績效指標 (Strategy {self.get_strategy_name()})")
        print("=" * 50)
        print(f"年化報酬率: {metrics['profitability']['annualReturn']:.2%}")
        print(f"最大回檔: {metrics['risk']['maxDrawdown']:.2%}")
        print(f"總交易次數: {self.report.get_trades().shape[0]} 筆")
        print("=" * 50)

    def get_report(self):
        return self.report if self.report else "report物件為空，請先運行策略"
