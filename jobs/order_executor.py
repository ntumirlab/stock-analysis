import argparse
import datetime
import importlib
import logging
import os
import traceback
from zoneinfo import ZoneInfo
from utils.logger_manager import LoggerManager
from utils.authentication import Authenticator
from utils.config_loader import ConfigLoader
from utils.reservation_handler import ReservationHandlerFactory
from utils.finlab_patcher import apply_finlab_patches  # 自動修補 finlab
from utils.notifier import create_notification_manager
from finlab.portfolio import Portfolio, PortfolioSyncManager
from dao import OrderDAO, AccountDAO
from utils.stock_mapper import StockMapper
from core.notification_formats import format_order_summary

# 在導入 finlab 後立即應用補丁
apply_finlab_patches()

logger = logging.getLogger(__name__)

# 可「實盤下單」的策略白名單（刻意與 backtest_executor 的清單分開維護：
# 不是所有可回測的策略都允許被拿來下單）。GoldenAIStrategy 需要 config
# 參數，於 load_strategy 內特別處理，不在此表。
ORDERABLE_STRATEGIES = {
    'TibetanMastiffTWStrategy': ('strategy_class.tibetanmastiff_tw_strategy', 'TibetanMastiffTWStrategy'),
    'PeterWuStrategy': ('strategy_class.peterwu_tw_strategy', 'PeterWuStrategy'),
    'AlanTWStrategyEFGSimple': ('strategy_class.alan_tw_strategy_efg_simple', 'AlanTWStrategyEFGSimple'),
    'AlanTWStrategyEFG95Simple': ('strategy_class.alan_tw_strategy_efg95_simple', 'AlanTWStrategyEFG95Simple'),
    'AlanTWStrategyEFG95Full': ('strategy_class.alan_tw_strategy_efg95_full', 'AlanTWStrategyEFG95Full'),
    'AlanTWStrategyACESimple': ('strategy_class.alan_tw_strategy_ace_simple', 'AlanTWStrategyACESimple'),
    'AlanTWStrategyEFGNotStart': ('strategy_class.alan_tw_strategy_efg_not_start', 'AlanTWStrategyEFGNotStart'),
    'AlanTWStrategyEFG95ACEFull': ('strategy_class.alan_tw_strategy_efg95_ace_full', 'AlanTWStrategyEFG95ACEFull'),
    'AlanTWStrategyEFG95ACESimple': ('strategy_class.alan_tw_strategy_efg95_ace_simple', 'AlanTWStrategyEFG95ACESimple'),
    'RAndDManagementStrategy': ('strategy_class.r_and_d_management_strategy', 'RAndDManagementStrategy'),
    'AlanTWStrategyMarketRegime': ('strategy_class.alan_tw_strategy_market_regime', 'AlanTWStrategyMarketRegime'),
}

class OrderExecutor:
    def __init__(self, user_name, market_order, broker_name, view_only, config_path="config.yaml", base_log_directory="logs"):
        self.user_name = user_name
        self.market_order = market_order
        self.broker_name = broker_name
        self.view_only = view_only

        self.config_loader = ConfigLoader(config_path)
        self.config_loader.load_global_env_vars()
        self.config_loader.load_user_config(user_name, broker_name)

        self.auth = Authenticator(self.config_loader)
        self.auth.login_finlab()
        self.account = self.auth.login_broker(broker_name)

        self.order_timestamp = datetime.datetime.now(ZoneInfo("Asia/Taipei"))
        self.logger_manager = LoggerManager(
            base_log_directory=base_log_directory,
            current_datetime=self.order_timestamp
        )
        self.log_file = self.logger_manager.setup_logging()
        logger.info(f"user_name: {self.user_name}, broker_name: {self.broker_name}")

        self.order_dao = OrderDAO()
        self.account_dao = AccountDAO()
        self.stock_mapper = StockMapper()
        self.notifier = create_notification_manager(self.config_loader.config.get('notification', {}), logger)

    def run_strategy_and_sync(self):
        strategy_class_name = self.config_loader.get_user_constant("strategy_class_name")
        strategies = self.load_strategies(strategy_class_name)

        reports = {}
        for name, (strategy, weight) in strategies.items():
            logger.info(f"--- 策略 {name} (weight={weight:.4f}) ---")
            report = strategy.run_strategy()
            if report is None:
                logger.info(f"{name} 今日無目標持股與歷史部位，跳過")
                continue
            reports[name] = (report, weight)

        if not reports:
            logger.info("所有策略今日皆無目標持股與歷史部位，跳過下單")
            return

        # 排除指定成分股
        excluded_stocks = self.config_loader.get_user_constant("excluded_stocks") or []
        if excluded_stocks:
            logger.info(f"排除成分股: {excluded_stocks}")

        port = Portfolio(reports)
        pm_name = f"{self.user_name}_{self.broker_name}"
        try:
            pm = PortfolioSyncManager.from_local(name=pm_name)
        except FileNotFoundError:
            pm = PortfolioSyncManager()

        total_balance = self.account.get_total_balance()
        logger.info(f"Total balance: {total_balance}")
        if total_balance <= 0:
            raise ValueError(f"{self.user_name}'s total balance is not positive. Please check your {self.broker_name} account balance.")

        safety_weight = self.config_loader.get_user_constant("rebalance_safety_weight")
        pm.update(port, total_balance=total_balance, rebalance_safety_weight=safety_weight, odd_lot=True, force_override_difference=True, smooth_transition=False, excluded_stock_ids=excluded_stocks)
        pm.to_local(name=pm_name)

        # 創建 order_executor（不實際下單，只用來顯示警示股）
        order_executor = pm.create_order_executor(self.account)
        order_executor.show_alerting_stocks()

        # 處理警示股圈存
        if not self.view_only:
            self._handle_alerting_stocks_reservation()

        # 執行同步下單（會打印完整下單資訊）
        pm.sync(self.account, market_order=self.market_order, view_only=self.view_only)
        logger.info("Portfolio synced")

        order_logs = self.logger_manager.extract_order_logs(self.log_file)

        if not order_logs:
            logger.warning("Today not have any order")
            return
        else:

            for order in order_logs:
                order['stock_name'] = self.stock_mapper.map(order['stock_id'])

            account_name = self.user_name+"_"+self.broker_name
            account_id = self.account_dao.get_account_id(account_name, broker_name=self.broker_name, user_name=self.user_name)
            self.order_dao.insert_order_logs(order_logs, account_id, self.order_timestamp, view_only=self.view_only)

            # 下單摘要通知（send_message 內部吞例外，通知失敗不影響下單流程）
            self.notifier.send_success(
                task_name="早盤下單摘要",
                body=format_order_summary(order_logs, view_only=self.view_only),
                user_name=self.user_name,
                broker_name=self.broker_name,
            )


    def _handle_alerting_stocks_reservation(self):
        """處理警示股圈存（使用策略模式支援多券商）"""
        # 從 log 提取警示股資訊
        alerting_stocks = self.logger_manager.extract_alerting_stocks(self.log_file)

        # 建立對應券商的圈存處理器
        handler = ReservationHandlerFactory.create(self.broker_name, self.account)

        # 執行圈存
        handler.handle_alerting_stocks(alerting_stocks)

    def load_strategies(self, strategy_class_name):
        """回傳 {名稱: (策略實例, 權重)}；名稱是 PortfolioSyncManager state 的 key，實倉後不可改。"""
        if strategy_class_name == 'GoldenAIStrategy':
            from core.trading_cycles import build_tranche_specs
            from strategy_class.golden_ai_order_adapter import GoldenAIOrderAdapter
            frequency = self.config_loader.get_user_constant('golden_ai_frequency') or 'weekly'
            hold_weeks = int(self.config_loader.get_user_constant('hold_weeks') or 1)
            cycle_start_date = self.config_loader.get_user_constant('cycle_start_date')
            if not cycle_start_date:
                raise ValueError(
                    "GoldenAIStrategy 需要在 config 的 constant 設定 cycle_start_date（第一個買入日，如 '2026-07-06'）"
                )
            invest_ratio = float(self.config_loader.get_user_constant('invest_ratio') or 1.0)
            # 滾動 tranche：週頻進場、持有 hold_weeks 週 → hold_weeks 份錯開 7 天無縫輪替，
            # 各份均分 invest_ratio，其餘留現金
            specs = build_tranche_specs(str(cycle_start_date), hold_weeks, invest_ratio)
            return {
                name: (GoldenAIOrderAdapter(frequency=frequency, hold_weeks=hold_weeks,
                                            cycle_start_date=anchor), weight)
                for name, anchor, weight in specs
            }

        entry = ORDERABLE_STRATEGIES.get(strategy_class_name)
        if entry is None:
            raise ValueError(f"Unknown strategy class: {strategy_class_name}")
        module_path, class_name = entry
        strategy_class = getattr(importlib.import_module(module_path), class_name)
        return {'strategy': (strategy_class(), 1.0)}

if __name__ == "__main__":
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root_dir)

    parser = argparse.ArgumentParser(description="Run OrderExecutor")
    parser.add_argument("--user_name", required=True, help="User name (e.g., junting)")
    parser.add_argument("--broker_name", required=True, help="Broker name (e.g., fugle)")
    parser.add_argument("--view_only", action='store_true', help="Run in view-only mode")

    args = parser.parse_args()
    logger.info(f"args: {args}")

    # 初始化通知管理器
    config_loader = ConfigLoader(os.path.join(root_dir, "config.yaml"))
    notifier = create_notification_manager(config_loader.config.get('notification', {}), logger)

    try:
        order_executor = OrderExecutor(
            user_name=args.user_name,
            market_order=True,
            broker_name=args.broker_name,
            view_only=args.view_only,
            config_path = os.path.join(root_dir, "config.yaml"),
            base_log_directory = os.path.join(root_dir, "logs")
        )
        order_executor.run_strategy_and_sync()
    except Exception as e:
        logger.exception(e)

        # 發送錯誤通知
        notifier.send_error(
            task_name="早盤下單",
            error_message=str(e),
            user_name=args.user_name,
            broker_name=args.broker_name,
            error_traceback=traceback.format_exc()
        )

    # python -m jobs.order_executor --user_name junting --broker_name fugle --view_only
    # python -m jobs.order_executor --user_name junting --broker_name shioaji --view_only
    # python -m jobs.order_executor --user_name alan --broker_name shioaji --view_only
