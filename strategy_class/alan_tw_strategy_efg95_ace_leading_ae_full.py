"""EFG95% + ACE + 領先潛力族群AE 聯集（完整出場）— 詳見 docs/alan_tw_strategy_efg95_ace_leading_ae_full.md"""

from .alan_tw_strategy_efg95_ace_full import AlanTWStrategyEFG95ACEFull, _ACE_A90C90Full
from .alan_tw_strategy_efg95_full import AlanTWStrategyEFG95Full
from .alan_tw_strategy_leading_ae_full import AlanTWStrategyLeadingAEFull


class AlanTWStrategyEFG95ACELeadingAEFull(AlanTWStrategyEFG95ACEFull):
    """
    三個分量各自計算進場訊號，出場統一為完整出場，持倉取聯集：
        EFG95%、ACE(A90% C90% E)、領先潛力族群AE92%

    回測顯示領先AE92% 九成交易與 EFG95%+ACE 重疊，聯集對年化與回檔幫助有限
    （詳見 Notion「EFG95%+ACE 與 領先潛力族群AE 單獨回測、聯集回測比較」）；
    但 Alan 為手動操作，需要一份不漏掉任何訊號的完整清單，故聯集仍列為正式交付模型。
    """

    COMPONENTS = (AlanTWStrategyEFG95Full, _ACE_A90C90Full, AlanTWStrategyLeadingAEFull)

    def get_strategy_name(self):
        return "EFG95%_加_ACE_A90C90E_加_LeadingAE92%_完整出場"
