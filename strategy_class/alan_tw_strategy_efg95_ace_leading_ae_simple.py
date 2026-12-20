"""EFG95% + ACE + 領先潛力族群AE 聯集（簡單出場）— 詳見 docs/alan_tw_strategy_efg95_ace_leading_ae_simple.md"""

from .alan_tw_strategy_efg95_ace_leading_ae_full import AlanTWStrategyEFG95ACELeadingAEFull
from .alan_tw_strategy_efg95_ace_simple import _ACE_A90C90Simple
from .alan_tw_strategy_efg95_simple import AlanTWStrategyEFG95Simple
from .alan_tw_strategy_leading_ae_simple import AlanTWStrategyLeadingAESimple


class AlanTWStrategyEFG95ACELeadingAESimple(AlanTWStrategyEFG95ACELeadingAEFull):
    """同 AlanTWStrategyEFG95ACELeadingAEFull，但三個分量的出場統一為簡單出場"""

    COMPONENTS = (AlanTWStrategyEFG95Simple, _ACE_A90C90Simple, AlanTWStrategyLeadingAESimple)

    def get_strategy_name(self):
        return "EFG95%_加_ACE_A90C90E_加_LeadingAE92%_簡單出場"
