"""
主程序模块
协调各个模块完成新闻抓取、分析和发送
"""

import logging
import sys
import traceback
from datetime import datetime
from typing import Optional

from config_loader import ConfigLoader
from logger_config import setup_logger
from news_fetcher import NewsFetcher
from commodity_fetcher import CommodityFetcher
from market_data_fetcher import MarketDataFetcher
from macro_fetcher import MacroFetcher
from oge_disclosure_fetcher import OgeDisclosureFetcher
from ashare_crash_fetcher import AshareCrashFetcher
from ashare_crash_signals import evaluate_ashare_crash
from fed_rate_outlook import FedRateOutlookFetcher, evaluate_fed_rate_outlook
from gold_signals import evaluate_gold_signals
from sentiment_fetcher import SentimentFetcher
from llm_analyzer import LLMAnalyzer
from email_sender import EmailSender
from data_storage import DataStorage

logger = logging.getLogger(__name__)


class NewsAnalyzerApp:
    """新闻分析应用主类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化应用
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config_loader = ConfigLoader(config_path)
        self.config = self.config_loader.config
        
        # 设置日志
        setup_logger(self.config)
        logger.info("=" * 60)
        logger.info("全球新闻分析系统启动")
        logger.info("=" * 60)
        
        # 验证配置
        if not self.config_loader.validate_config():
            logger.warning("配置验证未通过，某些功能可能无法正常工作")
        
        # 初始化各个模块
        try:
            self.fetcher = NewsFetcher(self.config)
            self.commodity_fetcher = CommodityFetcher(self.config)
            self.market_data_fetcher = MarketDataFetcher(self.config)
            self.macro_fetcher = MacroFetcher(self.config)
            self.oge_disclosure_fetcher = OgeDisclosureFetcher(self.config)
            self.ashare_crash_fetcher = AshareCrashFetcher(self.config)
            self.fed_outlook_fetcher = FedRateOutlookFetcher(self.config)
            self.sentiment_fetcher = SentimentFetcher(self.config)
            self.analyzer = LLMAnalyzer(self.config)
            self.email_sender = EmailSender(self.config)
            self.storage = DataStorage(self.config)
            
            logger.info("所有模块初始化成功")
        except Exception as e:
            logger.error(f"模块初始化失败: {e}")
            raise
    
    def run(self) -> bool:
        """
        运行完整的新闻分析流程
        
        Returns:
            是否执行成功
        """
        try:
            start_time = datetime.now()
            logger.info(f"开始执行新闻分析任务: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # 1. 抓取新闻
            logger.info("步骤 1/5: 抓取新闻...")
            articles = self.fetcher.fetch_all_news()
            
            if not articles:
                logger.warning("未抓取到任何新闻文章")
                self._send_error_notification("未能抓取到新闻")
                return False
            
            logger.info(f"成功抓取 {len(articles)} 篇文章")

            # 1.5 抓取大宗商品价格与趋势
            logger.info("步骤 1.5/5: 抓取大宗商品价格与趋势...")
            commodity_data = self.commodity_fetcher.fetch_all_commodities()
            commodity_count = len(commodity_data.get('items', []))
            if commodity_count > 0:
                logger.info(f"成功抓取 {commodity_count} 个大宗商品品种")
            else:
                logger.info("未抓取到大宗商品数据，将仅基于新闻进行商品分析")
            
            # 1.6 抓取美股/A股/韩股市场与行业趋势
            logger.info("步骤 1.6/5: 抓取市场与行业行情...")
            market_data = self.market_data_fetcher.fetch_all_markets()
            logger.info("成功抓取 %d 个市场资产", len(market_data.get("items", [])))

            # 1.65 抓取全球流动性、财政债务、通胀与利率预期
            logger.info("步骤 1.65/5: 抓取宏观指标（债务/M2/通胀/利率）...")
            macro_data = self.macro_fetcher.fetch_all_macro()
            logger.info("成功抓取 %d 个宏观指标", len(macro_data.get("items", [])))

            # 1.7 汇总行业舆情
            logger.info("步骤 1.7/5: 汇总行业舆情...")
            sentiment_data = self.sentiment_fetcher.fetch(articles, market_data)

            # 1.72 A股大跌五问：融资/估值采集与评分
            logger.info("步骤 1.72/5: 评估 A 股大跌五问评分...")
            crash_inputs = self.ashare_crash_fetcher.fetch_inputs()
            gold_signal_snapshot = evaluate_gold_signals(
                commodity_data,
                macro_data,
                self.config.get("gold_signals", {}),
            )
            ashare_crash_assessment = evaluate_ashare_crash(
                market_data=market_data,
                crash_inputs=crash_inputs,
                macro_data=macro_data,
                gold_signals=gold_signal_snapshot,
                config=self.config.get("ashare_crash_assessment", {}),
            )
            logger.info(
                "A股五问总分 %.1f/%s，操作倾向：%s",
                ashare_crash_assessment.get("total_score", 0),
                ashare_crash_assessment.get("max_score", 5),
                ashare_crash_assessment.get("action_bias", ""),
            )

            # 1.73 美联储利率路径预期与 FOMC 时点提醒（单源失败不中断日报）
            logger.info("步骤 1.73/5: 评估美联储加息预期与会议时点...")
            try:
                fed_inputs = self.fed_outlook_fetcher.fetch_inputs(articles)
                fed_rate_outlook = evaluate_fed_rate_outlook(
                    fed_inputs, self.config.get("fed_rate_outlook", {})
                )
                next_meeting = fed_rate_outlook.get("next_meeting") or {}
                logger.info(
                    "美联储：%s；下次决议日 %s（%s 天后，提醒级别 %s）",
                    (fed_rate_outlook.get("lean") or {}).get("label", "未知"),
                    next_meeting.get("decision_date", "缺失"),
                    next_meeting.get("days_until", "N/A"),
                    next_meeting.get("alert_level", "N/A"),
                )
            except Exception as exc:
                logger.warning("美联储加息预期评估失败，已降级跳过: %s", exc)
                fed_rate_outlook = {}

            # 1.75 抓取特朗普 OGE 官方交易与年度持仓披露
            logger.info("步骤 1.75/5: 抓取特朗普 OGE 官方财务披露...")
            disclosure_data = (
                self.oge_disclosure_fetcher.fetch_all_disclosures(articles)
            )
            logger.info(
                "成功读取 OGE 披露文件 %d 份、交易 %d 笔、年度持仓基线 %d 项",
                len(disclosure_data.get("filings", [])),
                len(disclosure_data.get("transactions", [])),
                len(disclosure_data.get("holdings", [])),
            )

            # 2. 保存新闻和市场缓存
            logger.info("步骤 2/5: 保存新闻缓存...")
            self.storage.save_news_cache(articles)
            self.storage.save_market_cache(
                market_data,
                sentiment_data,
                disclosure_data,
                ashare_crash_assessment,
                fed_rate_outlook,
            )

            # 2.5 加载配置的历史新闻窗口（用于黑天鹅对比分析）
            history_days = self.config.get("storage", {}).get("historical_news_days", 5)
            logger.info("步骤 2.5/5: 加载历史新闻缓存（过去%d天）...", history_days)
            historical_news = self.storage.load_historical_news_cache(days=history_days)
            if historical_news:
                logger.info(
                    f"已加载 {len(historical_news)} 天历史数据: "
                    + ", ".join(sorted(historical_news.keys()))
                )
            else:
                logger.info("无历史新闻缓存，仅使用今日数据")

            # 3. 分析新闻
            logger.info("步骤 3/5: 使用大模型分析新闻...")
            analysis_result = self.analyzer.analyze_news(
                articles,
                historical_news=historical_news,
                commodity_data=commodity_data,
                market_data=market_data,
                sentiment_data=sentiment_data,
                macro_data=macro_data,
                disclosure_data=disclosure_data,
                ashare_crash_assessment=ashare_crash_assessment,
                fed_rate_outlook=fed_rate_outlook,
            )
            
            if not analysis_result or not analysis_result.get('analysis'):
                logger.error("新闻分析失败")
                self._send_error_notification("新闻分析失败")
                return False
            
            logger.info("新闻分析完成")
            
            # 4. 保存分析报告
            logger.info("步骤 4/5: 保存分析报告...")
            report_path = self.storage.save_analysis_report(analysis_result)
            logger.info(f"报告已保存: {report_path}")
            
            # 5. 发送邮件
            logger.info("步骤 5/5: 发送分析报告邮件...")
            email_success = self.email_sender.send_analysis_report(analysis_result)
            
            if not email_success:
                logger.error("邮件发送失败")
                return False
            
            # 6. 清理旧缓存
            logger.info("清理过期缓存...")
            self.storage.clean_old_cache()
            
            # 完成
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.info("=" * 60)
            logger.info(f"任务执行成功！耗时: {duration:.2f} 秒")
            logger.info("=" * 60)
            
            return True
        
        except Exception as e:
            logger.error(f"任务执行失败: {e}")
            logger.error(traceback.format_exc())
            self._send_error_notification(f"任务执行异常: {str(e)}")
            return False
    
    def _send_error_notification(self, error_message: str):
        """
        发送错误通知邮件
        
        Args:
            error_message: 错误信息
        """
        try:
            subject = "⚠️ 全球新闻分析系统 - 执行失败"
            html_body = f"""
<html>
<body style="font-family: Arial, sans-serif; padding: 20px;">
    <h2 style="color: #dc3545;">任务执行失败</h2>
    <p><strong>时间:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    <p><strong>错误信息:</strong></p>
    <div style="background-color: #f8d7da; border: 1px solid #f5c6cb; padding: 15px; border-radius: 5px;">
        {error_message}
    </div>
    <p style="margin-top: 20px; color: #666;">请检查日志文件获取详细信息</p>
</body>
</html>
"""
            plain_body = f"任务执行失败\n\n时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n错误: {error_message}"
            
            self.email_sender.send_email(
                subject=subject,
                html_body=html_body,
                plain_body=plain_body
            )
        except Exception as e:
            logger.error(f"发送错误通知失败: {e}")


def main():
    """主函数"""
    try:
        # 检查命令行参数
        config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
        
        # 创建并运行应用
        app = NewsAnalyzerApp(config_path)
        success = app.run()
        
        # 根据执行结果设置退出码
        sys.exit(0 if success else 1)
    
    except KeyboardInterrupt:
        logger.info("用户中断执行")
        sys.exit(130)
    
    except Exception as e:
        logger.error(f"程序异常退出: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()

