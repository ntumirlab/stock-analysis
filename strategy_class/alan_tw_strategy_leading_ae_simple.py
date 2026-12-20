"""領先潛力族群 AE 簡單出場 — 詳見 docs/alan_tw_strategy_leading_ae_simple.md

進場條件與領先潛力族群 AE 完整出場（AlanTWStrategyLeadingAEFull）完全相同，僅出場改為簡單出場。
"""

from .alan_tw_strategy_leading_ae_full import AlanTWStrategyLeadingAEFull


class AlanTWStrategyLeadingAESimple(AlanTWStrategyLeadingAEFull):

    sell_type = 'simple'

    def get_strategy_name(self):
        return f"Leading_AE{self.new_high_pct:.0%}_簡單出場"
