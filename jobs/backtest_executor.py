import argparse
import importlib
import logging
import os
import traceback
from core.report_rewrap import rewrap_report_html
from utils.config_loader import ConfigLoader
from utils.logger_manager import LoggerManager
from utils.notifier import create_notification_manager
from datetime import datetime
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

# 可回測的策略：名稱 → (module, class)。lazy import 避免一次載入所有策略模組。
BACKTEST_STRATEGIES = {
    'TibetanMastiffTWStrategy': ('strategy_class.tibetanmastiff_tw_strategy', 'TibetanMastiffTWStrategy'),
    'PeterWuStrategy': ('strategy_class.peterwu_tw_strategy', 'PeterWuStrategy'),
    'AlanTWStrategyEFGSimple': ('strategy_class.alan_tw_strategy_efg_simple', 'AlanTWStrategyEFGSimple'),
    'AlanTWStrategyEFG95Simple': ('strategy_class.alan_tw_strategy_efg95_simple', 'AlanTWStrategyEFG95Simple'),
    'AlanTWStrategyEFG95Full': ('strategy_class.alan_tw_strategy_efg95_full', 'AlanTWStrategyEFG95Full'),
    'AlanTWStrategyACESimple': ('strategy_class.alan_tw_strategy_ace_simple', 'AlanTWStrategyACESimple'),
    'AlanTWStrategyEFGNotStart': ('strategy_class.alan_tw_strategy_efg_not_start', 'AlanTWStrategyEFGNotStart'),
    'AlanTWStrategyEFG95ACEFull': ('strategy_class.alan_tw_strategy_efg95_ace_full', 'AlanTWStrategyEFG95ACEFull'),
    'AlanTWStrategyEFG95ACESimple': ('strategy_class.alan_tw_strategy_efg95_ace_simple', 'AlanTWStrategyEFG95ACESimple'),
    'AlanTWStrategyLeadingAESimple': ('strategy_class.alan_tw_strategy_leading_ae_simple', 'AlanTWStrategyLeadingAESimple'),
    'AlanTWStrategyLeadingAEFull': ('strategy_class.alan_tw_strategy_leading_ae_full', 'AlanTWStrategyLeadingAEFull'),
    'AlanTWStrategyEFG95ACELeadingAESimple': ('strategy_class.alan_tw_strategy_efg95_ace_leading_ae_simple', 'AlanTWStrategyEFG95ACELeadingAESimple'),
    'AlanTWStrategyEFG95ACELeadingAEFull': ('strategy_class.alan_tw_strategy_efg95_ace_leading_ae_full', 'AlanTWStrategyEFG95ACELeadingAEFull'),
    'RAndDManagementStrategy': ('strategy_class.r_and_d_management_strategy', 'RAndDManagementStrategy'),
    'AlanTWStrategyMarketRegime': ('strategy_class.alan_tw_strategy_market_regime', 'AlanTWStrategyMarketRegime'),
    'GoldenAITWStrategyWeekly': ('strategy_class.golden_ai_tw_strategy_weekly', 'GoldenAITWStrategyWeekly'),
    'GoldenAITWStrategyMonthly': ('strategy_class.golden_ai_tw_strategy_monthly', 'GoldenAITWStrategyMonthly'),
    'GoldenAITWStrategyWeekly4W': ('strategy_class.golden_ai_tw_strategy_weekly_4w', 'GoldenAITWStrategyWeekly4W'),
    'OscarAndOrStrategy': ('strategy_class.oscar.oscar_strategy_andor', 'OscarAndOrStrategy'),
    'OscarCompositeStrategy': ('strategy_class', 'OscarCompositeStrategy'),
    '2560AndOrTWStrategy': ('strategy_class', '_2560AndOrTWStrategy'),
}

class BacktestExecutor:
    def __init__(self, strategy_class_name, config_path="config.yaml", base_log_directory="logs"):
        self.strategy_class_name = strategy_class_name
        self.backtest_timestamp = datetime.now(ZoneInfo("Asia/Taipei"))
        self.logger_manager = LoggerManager(
            base_log_directory=base_log_directory,
            current_datetime=self.backtest_timestamp,
        )
        self.config_loader = ConfigLoader(config_path)
        self.config_loader.load_global_env_vars()
        self.log_file = self.logger_manager.setup_logging()

    def run_strategy_and_save(self):
        strategy = self.load_strategy()
        is_golden_ai = self.strategy_class_name in ('GoldenAITWStrategyWeekly', 'GoldenAITWStrategyMonthly', 'GoldenAITWStrategyWeekly4W')
        if is_golden_ai:
            strategy.run_strategy()
        else:
            report = strategy.run_strategy()
            self.save_finlab_report(report)


    def save_finlab_report(self, report, base_directory="assets/"):
        subdirectory = self.strategy_class_name
        report_directory = os.path.join(base_directory, subdirectory)
        if not os.path.exists(report_directory):
            os.makedirs(report_directory)
        datetime_str = self.backtest_timestamp.strftime("%Y-%m-%d_%H-%M-%S")
        save_report_path = os.path.join(report_directory, f"{datetime_str}.html")
        report.display(save_report_path=save_report_path)
        self._apply_report_template(save_report_path)

    def _apply_report_template(self, report_path, template_path="assets/finlab_report_template.html"):
        """維持報告舊版外觀：finlab 2.x 改版了報告前端，把資料重包進 1.x 模板。

        模板不存在或資料抽取失敗時保留 finlab 原始輸出。
        """
        if not os.path.exists(template_path):
            logger.warning(f"報告模板不存在，保留 finlab 原始輸出: {template_path}")
            return
        with open(report_path, 'r', encoding='utf-8') as f:
            report_html = f.read()
        with open(template_path, 'r', encoding='utf-8') as f:
            template_html = f.read()
        wrapped = rewrap_report_html(report_html, template_html)
        if wrapped is None:
            logger.warning("報告資料抽取失敗（finlab 輸出格式可能已變），保留原始輸出")
            return
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(wrapped)
        logger.info(f"報告已套用舊版模板外觀: {report_path}")


    def load_strategy(self):
        entry = BACKTEST_STRATEGIES.get(self.strategy_class_name)
        if entry is None:
            raise ValueError(f"Unknown strategy class: {self.strategy_class_name}")
        module_path, class_name = entry
        strategy_class = getattr(importlib.import_module(module_path), class_name)
        return strategy_class()

if __name__ == "__main__":
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root_dir)

    parser = argparse.ArgumentParser(description="Run BacktestExecutor")
    parser.add_argument("--strategy_class_name", required=True, help="strategy_class_name (e.g., TibetanMastiffTWStrategy)")

    args = parser.parse_args()
    logger.info(f"args: {args}")

    # 初始化通知管理器
    config_loader = ConfigLoader(os.path.join(root_dir, "config.yaml"))
    notifier = create_notification_manager(config_loader.config.get('notification', {}), logger)

    try:
        backtest_executor = BacktestExecutor(strategy_class_name=args.strategy_class_name)
        backtest_executor.run_strategy_and_save()
    except Exception as e:
        logger.exception(e)

        # 發送錯誤通知
        notifier.send_error(
            task_name="回測執行",
            error_message=str(e),
            error_traceback=traceback.format_exc()
        )

    # python -m jobs.backtest_executor --strategy_class_name AlanTwStrategy1
