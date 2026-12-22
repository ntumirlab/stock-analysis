"""策略類別的套件層級 re-export（PEP 562 lazy __getattr__）。

每個策略子模組都在 import 時載入 FinLab（透過 alan_tw_strategy_base），而
strategy_class/ 底下也放了不需要 FinLab 的純計算模組（market_regime_model.py、
taiwan_kd.py、taiwan_macd.py），供 tests/unit 在沒有 FinLab 的 CI 環境匯入。
若在此 eager import 各策略類別，光是 `import strategy_class.market_regime_model`
就會先執行這個 __init__.py、連帶載入 FinLab，CI 會因缺少 FinLab 而失敗。
改以 __getattr__ 延遲載入：只有實際存取 `strategy_class.XxxStrategy` 時才 import
對應子模組，`importlib.import_module('strategy_class')` 本身不觸碰 FinLab。
"""

_LAZY_EXPORTS = {
    'AlanTWStrategyBase': '.alan_tw_strategy_base',
    'AdjustTWMarketInfo': '.alan_tw_strategy_base',
    'AlanTWStrategyNotStartBase': '.alan_tw_strategy_not_start_base',

    # 上線策略
    'AlanTWStrategyEFGSimple': '.alan_tw_strategy_efg_simple',
    'AlanTWStrategyEFG95Simple': '.alan_tw_strategy_efg95_simple',
    'AlanTWStrategyEFG95Full': '.alan_tw_strategy_efg95_full',
    'AlanTWStrategyACESimple': '.alan_tw_strategy_ace_simple',
    'AlanTWStrategyEFGNotStart': '.alan_tw_strategy_efg_not_start',
    'AlanTWStrategyEFG95ACEFull': '.alan_tw_strategy_efg95_ace_full',
    'AlanTWStrategyEFG95ACESimple': '.alan_tw_strategy_efg95_ace_simple',
    'AlanTWStrategyLeadingAEFull': '.alan_tw_strategy_leading_ae_full',
    'AlanTWStrategyLeadingAESimple': '.alan_tw_strategy_leading_ae_simple',
    'AlanTWStrategyEFG95ACELeadingAEFull': '.alan_tw_strategy_efg95_ace_leading_ae_full',
    'AlanTWStrategyEFG95ACELeadingAESimple': '.alan_tw_strategy_efg95_ace_leading_ae_simple',

    'OscarAndOrStrategy': '.oscar.oscar_strategy_andor',
    'OscarCompositeStrategy': '.oscar.oscar_strategy_composite',
    '_2560AndOrTWStrategy': '._2560_tw_strategy_andor',
}


def __getattr__(name):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    module = importlib.import_module(module_name, __name__)
    return getattr(module, name)
