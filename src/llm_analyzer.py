"""
大模型分析模块
支持 OpenAI 和 Anthropic API
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import json
import re

from gold_signals import evaluate_gold_signals

logger = logging.getLogger(__name__)

_REPORT_ICON_PATTERN = re.compile(
    r'[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]'
)


class LLMAnalyzer:
    """大模型分析器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化分析器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.llm_config = config.get('llm', {})
        self.analysis_config = config.get('analysis', {})
        
        self.provider = self.llm_config.get('provider', 'openai')
        self.api_key = self.llm_config.get('api_key', '')
        self.model = self.llm_config.get('model', 'gpt-4o')
        self.base_url = self.llm_config.get('base_url', '')
        self.max_tokens = self.llm_config.get('max_tokens', 4000)
        self.temperature = self.llm_config.get('temperature', 0.7)
        self.timeout_seconds = self.llm_config.get('timeout_seconds', 600)
        self.max_retries = self.llm_config.get('max_retries', 2)
        
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """初始化 LLM 客户端"""
        try:
            if self.provider == 'openai' or self.provider == 'openai-compatible':
                from openai import OpenAI
                
                if self.base_url:
                    self.client = OpenAI(
                        api_key=self.api_key,
                        base_url=self.base_url,
                        timeout=self.timeout_seconds,
                        max_retries=self.max_retries,
                    )
                else:
                    self.client = OpenAI(
                        api_key=self.api_key,
                        timeout=self.timeout_seconds,
                        max_retries=self.max_retries,
                    )
                
                logger.info(f"初始化 OpenAI 客户端成功 (model: {self.model})")
            
            elif self.provider == 'anthropic':
                from anthropic import Anthropic
                self.client = Anthropic(
                    api_key=self.api_key,
                    timeout=self.timeout_seconds,
                    max_retries=self.max_retries,
                )
                logger.info(f"初始化 Anthropic 客户端成功 (model: {self.model})")
            
            else:
                raise ValueError(f"不支持的 LLM 提供商: {self.provider}")
        
        except Exception as e:
            logger.error(f"初始化 LLM 客户端失败: {e}")
            raise
    
    def analyze_news(
        self,
        articles: List[Any],
        historical_news: Dict[str, List[Dict]] = None,
        commodity_data: Dict[str, Any] = None,
        market_data: Dict[str, Any] = None,
        sentiment_data: Dict[str, Any] = None,
        macro_data: Dict[str, Any] = None,
        disclosure_data: Dict[str, Any] = None,
        ashare_crash_assessment: Dict[str, Any] = None,
        fed_rate_outlook: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        分析新闻文章

        Args:
            articles: 今日新闻文章列表（NewsArticle 对象）
            historical_news: 过去 N 天历史新闻，格式为
                             {'YYYY-MM-DD': [article_dict, ...], ...}
            commodity_data: 大宗商品价格、趋势指标和可投资标的数据
            market_data: 美股/A股指数及行业趋势数据
            sentiment_data: 按行业聚合的新闻/舆情摘要
            macro_data: 财政债务、货币供应、通胀与利率预期相关宏观输入
            disclosure_data: 特朗普 OGE 官方交易与年度持仓披露
            ashare_crash_assessment: A股大跌后五问评分结果
            fed_rate_outlook: 美联储加息预期、会议时点与情景输入

        Returns:
            分析结果字典
        """
        if not articles:
            logger.warning("没有文章可供分析")
            return self._create_empty_analysis()

        try:
            # 准备新闻摘要（今日 + 历史）
            news_summary = self._prepare_news_summary(
                articles,
                historical_news or {},
                commodity_data or {},
                market_data or {},
                sentiment_data or {},
                macro_data or {},
                disclosure_data or {},
                ashare_crash_assessment or {},
                fed_rate_outlook or {},
            )

            # 构建 system / user 两段提示词
            system_prompt = self._build_system_prompt()
            user_prompt = self._build_user_prompt(news_summary)

            # 调用 LLM 进行分析
            analysis_text = self._strip_report_icons(
                self._call_llm(system_prompt, user_prompt)
            )

            # 历史天数统计
            history_days = len(historical_news) if historical_news else 0
            history_count = sum(len(v) for v in historical_news.values()) if historical_news else 0
            commodity_items = (commodity_data or {}).get('items', [])
            market_items = (market_data or {}).get('items', [])
            macro_items = (macro_data or {}).get('items', [])
            disclosure_filings = (disclosure_data or {}).get('filings', [])
            disclosure_transactions = (disclosure_data or {}).get(
                'transactions', []
            )
            disclosure_holdings = (disclosure_data or {}).get('holdings', [])

            result = {
                'analysis_time': datetime.now().isoformat(),
                'articles_count': len(articles),
                'history_days': history_days,
                'history_articles_count': history_count,
                'commodities_count': len(commodity_items),
                'commodity_data': commodity_data or {},
                'market_items_count': len(market_items),
                'market_data': market_data or {},
                'macro_items_count': len(macro_items),
                'macro_data': macro_data or {},
                'disclosure_filings_count': len(disclosure_filings),
                'disclosure_transactions_count': len(disclosure_transactions),
                'disclosure_holdings_count': len(disclosure_holdings),
                'disclosure_data': disclosure_data or {},
                'ashare_crash_assessment': ashare_crash_assessment or {},
                'ashare_crash_total_score': (
                    ashare_crash_assessment or {}
                ).get('total_score'),
                'fed_rate_outlook': fed_rate_outlook or {},
                'sentiment_data': sentiment_data or {},
                'regions_covered': self._get_regions(articles),
                'analysis': analysis_text,
                'raw_articles': [article.to_dict() for article in articles[:10]],
                'all_articles': [article.to_dict() for article in articles]
            }

            logger.info(
                f"新闻分析完成（今日 {len(articles)} 篇 + 历史 {history_days} 天 "
                f"{history_count} 篇）"
            )
            return result

        except Exception as e:
            logger.error(f"分析新闻失败: {e}")
            return self._create_empty_analysis()
    
    def _prepare_news_summary(
        self,
        articles: List[Any],
        historical_news: Dict[str, List[Dict]] = None,
        commodity_data: Dict[str, Any] = None,
        market_data: Dict[str, Any] = None,
        sentiment_data: Dict[str, Any] = None,
        macro_data: Dict[str, Any] = None,
        disclosure_data: Dict[str, Any] = None,
        ashare_crash_assessment: Dict[str, Any] = None,
        fed_rate_outlook: Dict[str, Any] = None,
    ) -> str:
        """
        准备新闻摘要，包含今日新闻和历史新闻，每条均标注日期

        Args:
            articles: 今日 NewsArticle 对象列表
            historical_news: {'YYYY-MM-DD': [article_dict,...]} 历史新闻字典
            commodity_data: 大宗商品价格、趋势指标和投资标的数据
            market_data: 美股/A股指数及行业趋势数据
            sentiment_data: 按行业聚合的新闻/舆情摘要
            macro_data: 财政债务、货币供应、通胀与利率预期相关宏观输入
            disclosure_data: 特朗普 OGE 官方交易与年度持仓披露
            ashare_crash_assessment: A股大跌后五问评分结果
            fed_rate_outlook: 美联储加息预期、会议时点与情景输入

        Returns:
            带日期标注的完整新闻摘要文本
        """
        today_str = datetime.now().strftime('%Y-%m-%d')
        summary_parts = []

        # ── 今日新闻 ──────────────────────────────────────────────
        summary_parts.append(f"# 【今日新闻 {today_str}】")

        regions: Dict[str, list] = {}
        for article in articles:
            regions.setdefault(article.region, []).append(article)

        for region, region_articles in regions.items():
            summary_parts.append(f"\n## {region.upper()} 地区:")
            for i, article in enumerate(region_articles[:10], 1):
                pub = article.published_at.strftime('%Y-%m-%d %H:%M') \
                    if hasattr(article.published_at, 'strftime') else str(article.published_at)
                desc = (article.description or '')[:200]
                summary_parts.append(
                    f"\n{i}. 【{article.source}】{article.title}\n"
                    f"   发布时间: {pub}\n"
                    f"   摘要: {desc}...\n"
                )

        # ── 美国政治热点 ───────────────────────────────────────────
        us_politics_articles = [
            article for article in articles
            if "us_politics" in getattr(article, "tags", [])
        ]
        if us_politics_articles:
            summary_parts.append(
                "\n\n# 【美国政治热点（仅供政治—经济传导分析）】"
                "\n> 这些标题是政治信号，不自动证明其与市场或战争存在因果关系。"
                "分析时须区分已证实事实、可能传导机制和待验证假设。"
            )
            for index, article in enumerate(us_politics_articles[:6], 1):
                pub = (
                    article.published_at.strftime("%Y-%m-%d %H:%M")
                    if hasattr(article.published_at, "strftime")
                    else str(article.published_at)
                )
                summary_parts.append(
                    f"\n{index}. 【{article.source}】{article.title}\n"
                    f"   发布时间: {pub}\n"
                    f"   摘要: {(article.description or '')[:180]}...\n"
                )

        # ── 历史新闻（过去 N 天）────────────────────────────────────
        if historical_news:
            sorted_dates = sorted(historical_news.keys(), reverse=True)
            summary_parts.append(
                f"\n\n# 【历史新闻参考（过去 {len(sorted_dates)} 天）】"
                f"\n> 注意：以下为历史新闻，请结合今日新闻进行对比分析，"
                f"识别事件发展脉络和潜在的黑天鹅信号。"
            )

            for date_str in sorted_dates:
                day_articles = historical_news[date_str]
                if not day_articles:
                    continue

                summary_parts.append(f"\n## [{date_str}]")

                # 按 region 分组
                hist_regions: Dict[str, list] = {}
                for a in day_articles:
                    hist_regions.setdefault(a.get('region', 'global'), []).append(a)

                for region, region_articles in hist_regions.items():
                    summary_parts.append(f"\n### {region.upper()} 地区:")
                    for i, a in enumerate(region_articles[:6], 1):  # 历史每地区最多6篇
                        pub = a.get('published_at', '')[:16]  # YYYY-MM-DDTHH:MM
                        title = a.get('title', '无标题')
                        source = a.get('source', '未知')
                        desc = (a.get('description') or '')[:150]
                        summary_parts.append(
                            f"\n{i}. 【{source}】{title}\n"
                            f"   发布时间: {pub}\n"
                            f"   摘要: {desc}...\n"
                        )

        # ── 大宗商品价格与趋势数据 ─────────────────────────────────
        if commodity_data and commodity_data.get('items'):
            summary_parts.append(
                "\n\n# 【大宗商品价格与趋势数据】"
                "\n> 以下为程序抓取的商品日线价格和趋势指标。请结合新闻事件、"
                "供需关系、美元利率和地缘政治进行预测，不要只机械外推价格。"
            )
            summary_parts.append(
                "\n| 品种 | 价格日期 | 当前价 | 1日涨跌 | 5日涨跌 | 20日涨跌 | MA5 | MA20 | MA60 | 趋势信号 | "
                "RSI14 | 偏离MA60 | 过热信号 | 可投资标的 |"
            )
            summary_parts.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )

            for item in commodity_data.get('items', []):
                targets = self._format_investment_targets(
                    item.get('investment_targets', {})
                )
                summary_parts.append(
                    "| {name} | {date} | {price} {unit} | {chg1} | {chg5} | "
                    "{chg20} | {ma5} | {ma20} | {ma60} | {signal} | {rsi} | "
                    "{deviation} | {overheat} | {targets} |".format(
                        name=item.get('name', ''),
                        date=item.get('price_date', ''),
                        price=self._format_number(item.get('price')),
                        unit=item.get('unit', ''),
                        chg1=self._format_pct(item.get('change_1d_pct')),
                        chg5=self._format_pct(item.get('change_5d_pct')),
                        chg20=self._format_pct(item.get('change_20d_pct')),
                        ma5=self._format_number(item.get('ma5')),
                        ma20=self._format_number(item.get('ma20')),
                        ma60=self._format_number(item.get('ma60')),
                        signal=item.get('trend_signal', '未知'),
                        rsi=self._format_number(item.get('rsi14')),
                        deviation=self._format_pct(item.get('ma60_deviation_pct')),
                        overheat=item.get('overheat_signal') or '数据不足',
                        targets=targets,
                    )
                )

            if commodity_data.get('errors'):
                summary_parts.append(
                    "\n> 部分商品抓取失败："
                    + "；".join(commodity_data.get('errors', [])[:5])
                )

        # ── 全球流动性、财政债务、通胀与利率预期 ───────────────────
        if macro_data and (macro_data.get('items') or macro_data.get('errors')):
            summary_parts.append(
                "\n\n# 【全球流动性、财政债务与利率数据】"
                "\n> 官方CPI优先使用 BLS；若缺失则明确写“数据缺失/未采集”。"
                "美国联邦债务仅使用 U.S. Treasury Fiscal Data；中国M2仅使用中国人民银行。"
                "债务扩张和M2增长不能直接等同于资产上涨，必须结合利率、信用需求、通胀和估值判断。"
                "联邦基金期货隐含利率=100-期货报价，反映市场对政策利率路径的定价，"
                "不是 CME FedWatch 会议加息概率。TIPS ETF 是市场对通胀/实际利率的综合定价代理，"
                "不得表述为官方CPI同比。"
            )
            if macro_data.get('items'):
                summary_parts.append(
                    "\n| 指标 | 类别 | 数据日期 | 数值 | 单位 | 1日；5日；20日变化 | 同比/1年 | 5年CAGR | 来源 | 说明 |"
                )
                summary_parts.append(
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
                )
                for item in macro_data.get('items', []):
                    summary_parts.append(
                        "| {name} | {category} | {date} | {value} | {unit} | {short_change} | "
                        "{annual_change} | {cagr5} | {source} | {note} |".format(
                            name=item.get('name', ''),
                            category=item.get('category', ''),
                            date=item.get('value_date', ''),
                            value=self._format_number(item.get('value')),
                            unit=item.get('unit', ''),
                            short_change="；".join(
                                self._format_macro_change(item, periods)
                                for periods in (1, 5, 20)
                            ),
                            annual_change=self._format_macro_annual_change(item),
                            cagr5=self._format_pct(item.get('cagr_5y_pct')),
                            source=item.get('source', ''),
                            note=(item.get('interpretation') or '')[:60],
                        )
                    )
            if macro_data.get('errors'):
                summary_parts.append(
                    "\n> 部分宏观数据抓取失败或未采集："
                    + "；".join(macro_data.get('errors', [])[:5])
                )

        # ── 黄金脆弱性信号（过热 × 利率/美元背离）──────────────────
        gold_config = getattr(self, 'config', {}).get('gold_signals', {})
        if gold_config.get('enabled', True) and (commodity_data or macro_data):
            gold_signals = evaluate_gold_signals(
                commodity_data, macro_data, gold_config
            )
            summary_parts.append(self._format_gold_signals(gold_signals))

        # ── 特朗普 OGE 官方交易与年度持仓披露 ──────────────────────
        if disclosure_data and any(
            disclosure_data.get(key)
            for key in (
                'filings',
                'transactions',
                'holdings',
                'background_news',
                'errors',
            )
        ):
            oge_config = getattr(self, 'config', {}).get('oge_disclosure', {})
            max_transactions = int(
                oge_config.get('max_prompt_transactions', 25)
            )
            max_holdings = int(oge_config.get('max_prompt_holdings', 15))
            transactions = sorted(
                disclosure_data.get('transactions', []),
                key=lambda item: (
                    item.get('amount_max_usd') or 0,
                    item.get('transaction_date') or '',
                ),
                reverse=True,
            )
            holdings = sorted(
                disclosure_data.get('holdings', []),
                key=lambda item: item.get('value_max_usd') or 0,
                reverse=True,
            )
            transaction_dates = sorted(
                item.get('transaction_date')
                for item in transactions
                if item.get('transaction_date')
            )
            purchase_count = sum(
                item.get('transaction_type') == 'Purchase'
                for item in transactions
            )
            sale_count = sum(
                item.get('transaction_type') == 'Sale'
                for item in transactions
            )
            summary_parts.append(
                "\n\n# 【特朗普 OGE 官方财务披露】"
                "\n> 一级证据仅为美国政府道德办公室 OGE 官方 278-T/278e。"
                "278-T只披露超过1,000美元且不属于豁免范围的已报告交易，"
                "存在30/45天申报窗口，金额为区间，并非实时或完整持仓。"
                "年度278e仅作为法定阈值和豁免后的持仓基线。"
                "标有 DISCRETIONARY ORDER 的交易不得表述为特朗普本人下令；"
                "无新报告也不代表没有交易。可信媒体仅作背景，不得补造官方字段。"
            )
            summary_parts.append(
                "\n披露数据截至：{date}；文件 {filings} 份；已解析交易 {transactions} 笔；"
                "年度持仓基线 {holdings} 项；缓存回退：{stale}。".format(
                    date=disclosure_data.get('data_as_of') or '未知',
                    filings=len(disclosure_data.get('filings', [])),
                    transactions=len(transactions),
                    holdings=len(holdings),
                    stale='是' if disclosure_data.get('stale_cache') else '否',
                )
            )
            summary_parts.append(
                "\n有效交易日期范围：{start} 至 {end}；按笔数统计：买入 {purchases} 笔、"
                "卖出 {sales} 笔。笔数不等于净金额，不得据此推断净增减仓。".format(
                    start=transaction_dates[0] if transaction_dates else '未知',
                    end=transaction_dates[-1] if transaction_dates else '未知',
                    purchases=purchase_count,
                    sales=sale_count,
                )
            )
            if disclosure_data.get('filings'):
                summary_parts.append(
                    "\n| 表单 | OGE收件日期 | 报告年度 | 解析状态 | OCR页数 | 解析说明 | 官方来源 |"
                )
                summary_parts.append("| --- | --- | --- | --- | --- | --- | --- |")
                for filing in disclosure_data.get('filings', [])[:8]:
                    summary_parts.append(
                        "| {form} | {date} | {year} | {status} | {ocr_pages} | "
                        "{note} | {source} |".format(
                            form=self._prompt_cell(filing.get('form_type')),
                            date=self._prompt_cell(filing.get('received_date')),
                            year=self._prompt_cell(filing.get('report_year')),
                            status=self._prompt_cell(filing.get('parse_status')),
                            ocr_pages=self._prompt_cell(
                                filing.get('ocr_pages', 0)
                            ),
                            note=self._prompt_cell(
                                filing.get('parse_note'), 80
                            ),
                            source=self._prompt_cell(filing.get('source_url')),
                        )
                    )
            if transactions:
                summary_parts.append(
                    "\n| 交易日期 | 资产 | 方向 | 金额区间 | 迟报 | 第三方裁量 | OGE来源 |"
                )
                summary_parts.append(
                    "| --- | --- | --- | --- | --- | --- | --- |"
                )
                for item in transactions[:max_transactions]:
                    summary_parts.append(
                        "| {date} | {asset} | {direction} | {amount} | {late} | "
                        "{discretionary} | {source} |".format(
                            date=self._prompt_cell(item.get('transaction_date')),
                            asset=self._prompt_cell(
                                item.get('asset_description'), 100
                            ),
                            direction=self._prompt_cell(
                                item.get('transaction_type')
                            ),
                            amount=self._prompt_cell(item.get('amount_range')),
                            late='是' if item.get('late_filing') else '否',
                            discretionary=(
                                '是' if item.get('discretionary_order') else '否/未识别'
                            ),
                            source=self._prompt_cell(item.get('source')),
                        )
                    )
            if holdings:
                summary_parts.append(
                    "\n| 年度持仓基线资产 | 类型 | 披露价值区间 | 报告期 | 解析置信度 | OGE来源 |"
                )
                summary_parts.append("| --- | --- | --- | --- | --- | --- |")
                for item in holdings[:max_holdings]:
                    summary_parts.append(
                        "| {asset} | {asset_type} | {value} | {date} | {confidence} | "
                        "{source} |".format(
                            asset=self._prompt_cell(
                                item.get('asset_description'), 100
                            ),
                            asset_type=self._prompt_cell(item.get('asset_type')),
                            value=self._prompt_cell(item.get('value_range')),
                            date=self._prompt_cell(item.get('as_of_date')),
                            confidence=self._prompt_cell(
                                item.get('parse_confidence')
                            ),
                            source=self._prompt_cell(item.get('source')),
                        )
                    )
            if disclosure_data.get('background_news'):
                summary_parts.append(
                    "\n【可信媒体背景，仅辅助解释，不是交易/持仓证据】"
                )
                for item in disclosure_data.get('background_news', [])[:6]:
                    summary_parts.append(
                        "- {date} | {source} | {title} | {url}".format(
                            date=self._prompt_cell(item.get('published_at'), 25),
                            source=self._prompt_cell(item.get('source')),
                            title=self._prompt_cell(item.get('title'), 140),
                            url=self._prompt_cell(item.get('url'), 200),
                        )
                    )
            if disclosure_data.get('errors'):
                summary_parts.append(
                    "\n> OGE 披露抓取或解析提示："
                    + "；".join(disclosure_data.get('errors', [])[:5])
                )

        # ── 美股/A股市场、行业与重点个股行情 ───────────────────────
        if market_data and market_data.get('items'):
            summary_parts.append(
                "\n\n# 【美股与A股市场/行业/重点个股趋势数据】"
                "\n> 行情为程序抓取的日线数据。分析时必须标注数据日期；"
                "不得把过期收盘数据表述为盘中实时行情。"
            )
            summary_parts.append(
                "\n| 市场 | 行业 | 标的 | 数据日期 | 收盘价 | 1日 | 5日 | 20日 | 20日回撤 | "
                "252日高点回撤 | 波动率 | 量能比 | 趋势 | 风险等级 |"
            )
            summary_parts.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            for item in market_data.get('items', []):
                summary_parts.append(
                    "| {market} | {sector} | {name} | {date} | {price} | {chg1} | "
                    "{chg5} | {chg20} | {drawdown} | {drawdown252} | {volatility} | "
                    "{volume_ratio} | {trend} | {risk_level} |".format(
                        market=item.get('market', ''),
                        sector=item.get('sector', ''),
                        name=item.get('name', ''),
                        date=item.get('price_date', ''),
                        price=self._format_number(item.get('price')),
                        chg1=self._format_pct(item.get('change_1d_pct')),
                        chg5=self._format_pct(item.get('change_5d_pct')),
                        chg20=self._format_pct(item.get('change_20d_pct')),
                        drawdown=self._format_pct(item.get('drawdown_20d_pct')),
                        drawdown252=self._format_pct(
                            item.get('drawdown_from_high_252d_pct')
                        ),
                        volatility=self._format_pct(item.get('volatility_20d_pct')),
                        volume_ratio=self._format_number(item.get('volume_ratio_20d')),
                        trend=item.get('trend_signal', '未知'),
                        risk_level=item.get('risk_level', '待评估'),
                    )
                )
            if market_data.get('errors'):
                summary_parts.append(
                    "\n> 部分市场数据抓取失败：" + "；".join(market_data['errors'][:5])
                )

        # ── A股大跌后五问评分 ──────────────────────────────────────
        if ashare_crash_assessment and (
            ashare_crash_assessment.get('conditions')
            or ashare_crash_assessment.get('errors')
        ):
            summary_parts.append(
                self._format_ashare_crash_assessment(ashare_crash_assessment)
            )

        # ── 美联储加息预期与 FOMC 时点 ──────────────────────────────
        if fed_rate_outlook and (
            fed_rate_outlook.get('next_meeting')
            or fed_rate_outlook.get('path')
            or fed_rate_outlook.get('missing')
        ):
            summary_parts.append(self._format_fed_rate_outlook(fed_rate_outlook))

        # ── 行业舆情摘要 ───────────────────────────────────────────
        if sentiment_data and sentiment_data.get('items'):
            summary_parts.append(
                "\n\n# 【行业舆情摘要】"
                "\n> 此摘要基于新闻标题及可选的公开社区标题，样本小或来源缺失时"
                "只能作为关注度信号，不能当作真实资金流或投资者整体情绪。"
            )
            summary_parts.append(
                "\n| 行业 | 样本量 | 新闻/社区样本 | 正/负面词命中 | 判断 | 主要主题 |"
            )
            summary_parts.append("| --- | --- | --- | --- | --- | --- |")
            for item in sentiment_data.get('items', []):
                summary_parts.append(
                    "| {sector} | {sample_size} | {news}/{guba} | {positive}/{negative} | "
                    "{sentiment} | {topics} |".format(
                        sector=item.get('sector', ''),
                        sample_size=item.get('sample_size', 0),
                        news=item.get('news_sample_size', 0),
                        guba=item.get('guba_sample_size', 0),
                        positive=item.get('positive_titles', 0),
                        negative=item.get('negative_titles', 0),
                        sentiment=item.get('sentiment', ''),
                        topics="、".join(item.get('topics', [])[:5]),
                    )
                )

        return "\n".join(summary_parts)

    @staticmethod
    def _format_number(value: Any) -> str:
        """格式化数字，供 prompt 表格使用。"""
        if value is None:
            return "N/A"
        try:
            return f"{float(value):.2f}"
        except (TypeError, ValueError):
            return str(value)

    @classmethod
    def _format_ashare_crash_assessment(cls, assessment: Dict[str, Any]) -> str:
        """把 A 股大跌五问评分格式化为输入块。"""
        interpretation = assessment.get('interpretation') or {}
        lines = [
            "\n\n# 【A股大跌后五问评分】",
            "> 程序规则评分，衡量赔率改善程度，不是底部确认或满仓信号。"
            "大跌≠便宜；便宜≠马上涨；马上涨≠长期赚钱。"
            "推荐标的只能选自下方候选清单（本轮已采集行情）。",
            "\n总分：**{total}/{max_score}**；解读：{label}；操作倾向：{bias}。".format(
                total=assessment.get('total_score', 0),
                max_score=assessment.get('max_score', 5),
                label=interpretation.get('label', '未知'),
                bias=assessment.get('action_bias')
                or interpretation.get('action_bias', ''),
            ),
            interpretation.get('summary', ''),
            "\n| 条件 | 分数 | 状态 | 依据 | 证据 | 缺失项 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for condition in assessment.get('conditions') or []:
            lines.append(
                "| {name} | {score}/{max_score} | {status} | {reason} | {evidence} | "
                "{missing} |".format(
                    name=cls._prompt_cell(condition.get('name')),
                    score=condition.get('score', 0),
                    max_score=condition.get('max_score', 1),
                    status=cls._prompt_cell(condition.get('status')),
                    reason=cls._prompt_cell(condition.get('reason'), 80),
                    evidence=cls._prompt_cell(
                        "；".join(condition.get('evidence') or []) or "无",
                        120,
                    ),
                    missing=cls._prompt_cell(
                        "；".join(condition.get('missing') or []) or "无",
                        60,
                    ),
                )
            )
        if assessment.get('candidates'):
            lines.append(
                "\n| 候选标的 | 角色 | 数据日期 | 收盘价 | 5日 | 252日高点回撤 | "
                "PE | PE分位 | 备注 |"
            )
            lines.append(
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
            )
            for item in assessment['candidates'][:8]:
                lines.append(
                    "| {name} | {role} | {date} | {price} | {chg5} | {dd} | "
                    "{pe} | {pe_pct} | {note} |".format(
                        name=cls._prompt_cell(item.get('name')),
                        role=cls._prompt_cell(item.get('role')),
                        date=cls._prompt_cell(item.get('price_date')),
                        price=cls._format_number(item.get('price')),
                        chg5=cls._format_pct(item.get('change_5d_pct')),
                        dd=cls._format_pct(
                            item.get('drawdown_from_high_252d_pct')
                        ),
                        pe=cls._format_number(item.get('pe')),
                        pe_pct=cls._format_pct(
                            (
                                None
                                if item.get('pe_percentile') is None
                                else float(item['pe_percentile']) * 100
                            )
                        ),
                        note=cls._prompt_cell(item.get('note'), 60),
                    )
                )
        if assessment.get('principles'):
            lines.append("三原则：" + "；".join(assessment['principles']))
        if assessment.get('scope_note'):
            lines.append(assessment['scope_note'])
        if assessment.get('errors'):
            lines.append(
                "> 采集提示：" + "；".join(assessment.get('errors', [])[:5])
            )
        if assessment.get('stale_cache'):
            lines.append("> 本轮使用了缓存输入，请在报告中注明。")
        return "\n".join(lines)

    @classmethod
    def _format_fed_rate_outlook(cls, outlook: Dict[str, Any]) -> str:
        """把美联储加息预期、会议时点与情景矩阵格式化为输入块。"""
        policy = outlook.get('policy_rate') or {}
        next_meeting = outlook.get('next_meeting') or {}
        lean = outlook.get('lean') or {}
        lines = [
            "\n\n# 【美联储加息预期与FOMC时点】",
            "> 隐含概率由月度联邦基金期货推导，是代理估算，不是 CME FedWatch 官方概率；"
            "情景矩阵是历史常见传导方向，不是价格预测，必须结合已定价程度调整。"
            "引用时必须标注数据日期与来源，缺失项写“数据缺失/未采集”。",
        ]
        if policy:
            lines.append(
                "\n当前政策利率：目标区间 {low}%–{high}%；EFFR {effr}%（{date}，{source}）；"
                "近5个有效日 EFFR 变动 {chg} bp；上一次 FOMC 决议日 {prev}。".format(
                    low=cls._format_number(policy.get('target_lower')),
                    high=cls._format_number(policy.get('target_upper')),
                    effr=cls._format_number(policy.get('effr')),
                    date=policy.get('effr_date') or '未知',
                    source=policy.get('source') or '未知来源',
                    chg=cls._format_number(outlook.get('recent_effr_change_bp')),
                    prev=outlook.get('previous_meeting_date') or '未知',
                )
            )
        else:
            lines.append("\n当前政策利率：数据缺失/未采集。")
        if next_meeting:
            lines.append(
                "\n时点提醒：下次 FOMC 决议日 **{decision}**（距今 **{days} 天**，"
                "提醒级别：{level}）；声明北京时间 {statement}，发布会 {presser}；"
                "{sep}；建议自 {prepare} 起进入决议前准备期；会议纪要预计 {minutes}；"
                "之后会议：{later}。".format(
                    decision=next_meeting.get('decision_date'),
                    days=next_meeting.get('days_until'),
                    level=next_meeting.get('alert_level'),
                    statement=next_meeting.get('statement_beijing'),
                    presser=next_meeting.get('press_conference_beijing'),
                    sep="本次含经济预测与点阵图（SEP）"
                    if next_meeting.get('has_sep')
                    else "本次不含点阵图",
                    prepare=next_meeting.get('prepare_from'),
                    minutes=next_meeting.get('minutes_expected'),
                    later="、".join(next_meeting.get('later_meetings') or []) or "无",
                )
            )
        else:
            lines.append("\n时点提醒：FOMC 会议日期数据缺失/未采集。")
        if lean:
            lines.append(
                "\n市场隐含倾向：**{label}**（下次会议隐含加息 {hike}、降息 {cut}；"
                "首次隐含加息概率≥50%的会议：{first}；至 {last} 累计隐含 {cum} bp）。".format(
                    label=lean.get('label', '数据缺失/未采集'),
                    hike=cls._format_ratio_pct(lean.get('next_meeting_hike_prob')),
                    cut=cls._format_ratio_pct(lean.get('next_meeting_cut_prob')),
                    first=lean.get('first_hike_meeting_ge_50pct') or '无',
                    last=lean.get('last_meeting') or 'N/A',
                    cum=cls._format_number(lean.get('cumulative_bp_to_last')),
                )
            )
        if outlook.get('path'):
            lines.append(
                "\n| 决议日 | 会前利率 | 会后隐含利率 | 隐含变动bp | 加息概率(近似) | "
                "降息概率(近似) | 加息概率5日变化(百分点) | 含点阵图 | 推导方式 |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for entry in outlook['path']:
                lines.append(
                    "| {date} | {pre} | {post} | {chg} | {hike} | {cut} | {d5} | "
                    "{sep} | {method}（置信度：{conf}） |".format(
                        date=entry.get('decision_date'),
                        pre=cls._format_number(entry.get('pre_rate')),
                        post=cls._format_number(entry.get('post_rate')),
                        chg=cls._format_number(entry.get('change_bp')),
                        hike=cls._format_ratio_pct(entry.get('hike_prob')),
                        cut=cls._format_ratio_pct(entry.get('cut_prob')),
                        d5=cls._format_number(entry.get('hike_prob_change_5d_pts')),
                        sep="是" if entry.get('has_sep') else "否",
                        method=cls._prompt_cell(entry.get('method') or '缺失', 50),
                        conf=entry.get('confidence'),
                    )
                )
        if outlook.get('futures_price_dates'):
            lines.append(
                "期货数据日期：" + "、".join(outlook['futures_price_dates'][-3:])
                + f"；合约数 {outlook.get('futures_contracts', 0)}。"
            )
        dots = outlook.get('dots') or {}
        if dots.get('available'):
            lines.append(
                "官方 SEP 中位数（FRED）："
                + "；".join(
                    f"{item['label']} {item['period']}年 {item['value']}%"
                    for item in dots.get('items', [])
                )
                + f"。{dots.get('note', '')}"
            )
        else:
            lines.append("官方 SEP 点阵：数据缺失/未采集。")
        news = outlook.get('news') or {}
        if news.get('items'):
            lines.append(
                "\n美联储利率相关新闻（共 {n} 条命中，偏鹰 {h}、偏鸽 {d}；{note}）：".format(
                    n=news.get('matched_count', 0),
                    h=news.get('hawkish_titles', 0),
                    d=news.get('dovish_titles', 0),
                    note=news.get('note', ''),
                )
            )
            for item in news['items']:
                lines.append(
                    "- [{stance}] {title}（{source}，{date}）".format(
                        stance=item.get('stance'),
                        title=item.get('title'),
                        source=item.get('source'),
                        date=str(item.get('published_at', ''))[:10],
                    )
                )
        else:
            lines.append("美联储利率相关新闻：本轮未命中，机构预测数据缺失/未采集。")
        lines.append("\n情景矩阵（历史常见传导方向，非预测）：")
        lines.append(
            "| 情景 | 股市 | 债市 | 贵金属 | 大宗商品 | 能源 |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for row in outlook.get('scenario_matrix') or []:
            lines.append(
                "| {scenario} | {equities} | {bonds} | {pm} | {commodities} | {energy} |".format(
                    scenario=cls._prompt_cell(row.get('scenario')),
                    equities=cls._prompt_cell(row.get('equities'), 120),
                    bonds=cls._prompt_cell(row.get('bonds'), 100),
                    pm=cls._prompt_cell(row.get('precious_metals'), 100),
                    commodities=cls._prompt_cell(row.get('commodities'), 100),
                    energy=cls._prompt_cell(row.get('energy'), 100),
                )
            )
        lines.append("\n应对时间线（可按持仓调整）：")
        for step in outlook.get('response_playbook') or []:
            lines.append(f"- {step.get('phase')}：{step.get('actions')}")
        lines.append(f"\n方法说明：{outlook.get('methodology', '')}")
        if outlook.get('stale_components'):
            lines.append(
                "> 以下组件使用缓存（需在报告中注明）："
                + "、".join(outlook['stale_components'])
            )
        if outlook.get('missing'):
            lines.append("> 缺失项：" + "；".join(outlook['missing']))
        if outlook.get('errors'):
            lines.append("> 采集提示：" + "；".join(outlook['errors'][:4]))
        return "\n".join(lines)

    @staticmethod
    def _format_ratio_pct(value: Any) -> str:
        """把 0-1 比例格式化为百分数。"""
        if value is None:
            return "N/A"
        try:
            return f"{float(value) * 100:.0f}%"
        except (TypeError, ValueError):
            return str(value)

    @classmethod
    def _format_gold_signals(cls, signals: Dict[str, Any]) -> str:
        """把黄金脆弱性信号格式化为输入块。"""
        lines = [
            "\n\n# 【黄金脆弱性信号：过热 × 利率/美元背离】",
            "> 程序规则计算的情景预警，不是价格预测。黄金定价核心是实际利率、美元与政策利率预期；"
            "地缘避险只能作为辅助理由，不能单独支撑加仓结论。",
        ]
        gold = signals.get('gold')
        if gold:
            lines.append(
                "\n黄金（{symbol}，{date}）：价格 {price}；20日 {chg20}；偏离MA60 {dev}；"
                "RSI14 {rsi}；趋势 {trend}；过热信号 {overheat}。".format(
                    symbol=signals.get('gold_symbol'),
                    date=gold.get('price_date') or '未知',
                    price=cls._format_number(gold.get('price')),
                    chg20=cls._format_pct(gold.get('change_20d_pct')),
                    dev=cls._format_pct(gold.get('ma60_deviation_pct')),
                    rsi=cls._format_number(gold.get('rsi14')),
                    trend=gold.get('trend_signal') or '未知',
                    overheat=gold.get('overheat_signal') or '数据不足',
                )
            )
        else:
            lines.append("\n黄金行情：数据缺失/未采集。")
        if signals.get('drivers'):
            lines.append("\n| 驱动 | 数据日期 | 最新值 | 5日变化 | 20日变化 | 对黄金 |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for driver in signals['drivers']:
                unit = driver.get('unit', '')
                fmt = lambda value: (
                    'N/A' if value is None else f"{float(value):+.2f}{unit}"
                )
                lines.append(
                    "| {name} | {date} | {value} | {chg5} | {chg20} | {stance} |".format(
                        name=driver.get('name'),
                        date=driver.get('value_date') or '未知',
                        value=cls._format_number(driver.get('value')),
                        chg5=fmt(driver.get('change_5d')),
                        chg20=fmt(driver.get('change_20d')),
                        stance=driver.get('stance'),
                    )
                )
        lines.append(
            "\n脆弱性等级：**{level}**；依据：{reason}。".format(
                level=signals.get('level', '数据缺失'),
                reason=signals.get('reason', ''),
            )
        )
        if signals.get('headwinds'):
            lines.append("逆风项：" + "；".join(signals['headwinds']) + "。")
        if signals.get('tailwinds'):
            lines.append("顺风项：" + "；".join(signals['tailwinds']) + "。")
        return "\n".join(lines)

    @staticmethod
    def _format_macro_change(item: Dict[str, Any], periods: int) -> str:
        """宏观指标优先显示点数变化，其次百分比变化。"""
        points_key = {
            1: "change_1d_pts",
            5: "change_5d_pts",
            20: "change_20d_pts",
        }.get(periods)
        pct_key = {
            1: "change_1d_pct",
            5: "change_5d_pct",
            20: "change_20d_pct",
        }.get(periods)
        if points_key and item.get(points_key) is not None:
            return f"{float(item[points_key]):+.2f}pt"
        if pct_key and item.get(pct_key) is not None:
            return f"{float(item[pct_key]):+.2f}%"
        if periods == 1 and item.get("change_1m_pct_pts") is not None:
            return f"{float(item['change_1m_pct_pts']):+.2f}pt"
        return "N/A"

    @staticmethod
    def _format_macro_annual_change(item: Dict[str, Any]) -> str:
        """格式化同比增速或一年规模变化。"""
        if item.get("yoy_pct") is not None:
            return f"{float(item['yoy_pct']):+.2f}% YoY"
        if item.get("change_1y_pct") is not None:
            return f"{float(item['change_1y_pct']):+.2f}%"
        return "N/A"

    @staticmethod
    def _prompt_cell(value: Any, limit: int = 80) -> str:
        """清理注入 prompt 表格的外部文本，避免破坏 Markdown 结构。"""
        text = " ".join(str(value if value is not None else "").split())
        return text.replace("|", "；")[:limit] or "N/A"

    @staticmethod
    def _format_pct(value: Any) -> str:
        """格式化百分比，供 prompt 表格使用。"""
        if value is None:
            return "N/A"
        try:
            return f"{float(value):+.2f}%"
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _format_investment_targets(targets: Dict[str, List[str]]) -> str:
        """压缩可投资标的列表，避免 prompt 过长。"""
        if not targets:
            return "未配置"

        parts = []
        for market, items in targets.items():
            if not items:
                continue
            clean_items = [str(item).replace("|", "/") for item in items[:4]]
            parts.append(f"{market}: {'、'.join(clean_items)}")
        return "；".join(parts) if parts else "未配置"
    
    def _build_legacy_system_prompt(self) -> str:
        """
        构建 system prompt：角色定义、分析框架、报告结构、行为准则。
        内容相对稳定，不含动态新闻数据。

        报告章节结构：
          1. 重要新闻速览
          2. 区域形势分析
          3. 全球经济趋势分析
          4. 地缘政治风险评估
          5. 黑天鹅事件预警（含收益最大化投资策略）
          6. 超高收益情景投资策略（新闻×黑天鹅×历史，主观概率与收益门槛）
          7. 中国A股专项分析（必选）
          8. 美股专项分析
          9. 港股专项分析
          10. 日本股市专项分析
          11/N. 未来预测
          12/N. 行动建议

        Returns:
            system prompt 字符串
        """
        focus_areas = self.analysis_config.get('focus_areas', [])
        output_language = self.analysis_config.get('output_language', 'zh-CN')
        include_predictions = self.analysis_config.get('include_predictions', True)
        include_a_share_analysis = self.analysis_config.get(
            'include_a_share_analysis', True
        )
        prediction_timeframe = self.analysis_config.get('prediction_timeframe', '未来1-3个月')
        short_term_timeframes = self.analysis_config.get(
            'short_term_timeframes', ['未来5个交易日', '未来1-4周']
        )
        a_share_focus = self.analysis_config.get('a_share_focus', [])
        us_market_focus = self.analysis_config.get('us_market_focus', [])
        if not a_share_focus:
            a_share_focus = [
                "沪深300指数趋势",
                "创业板/科创板机会",
                "行业板块轮动",
                "政策导向行业",
                "出口导向企业影响",
                "资金流向分析",
            ]

        focus_areas_text = "\n".join([f"- {area}" for area in focus_areas])
        short_term_text = "、".join(short_term_timeframes)
        us_market_focus_text = "\n".join([f"  - {item}" for item in us_market_focus])

        system = f"""你是一位资深的国际时事和金融分析专家，精通全球股市（A股、美股、港股、日股）与黑天鹅事件投资策略。

## 分析维度
每次分析须覆盖以下维度：
{focus_areas_text}

## 输出规范

### 格式要求（严格遵守）
- **必须使用标准 Markdown 格式输出**，报告将被渲染为 HTML 邮件，格式正确至关重要
- 章节标题使用 `###`（三级）和 `####`（四级），不要使用一级 `#` 或二级 `##` 标题
- 列表项使用 `- ` 开头，列表前后须有空行
- 有序步骤使用 `1.` `2.` `3.` 等编号列表，列表前后须有空行
- 重要词语、板块名、关键结论使用 `**粗体**` 标注
- 风险评级矩阵等结构化数据**必须使用 Markdown 表格**（`| 列1 | 列2 |` 格式）
- 引用/定义/注意事项使用 `> 引用块` 格式
- 不要输出 HTML 标签，不要使用 LaTeX，不要使用代码块包裹分析文本
- 禁止使用 Emoji、图标或装饰性符号；仅使用普通文本、Markdown 标题、列表和表格
- **禁止**输出 `$...$`、`\\(...\\)`、`\\[...\\]`、`\\rightarrow` 等 LaTeX/数学公式语法；事件传导链必须直接使用 Unicode 箭头 `→`
- 不要在报告开头和结尾添加额外的说明性语句

### 内容要求
- 语言：{output_language}
- 必须按以下章节结构输出完整报告，不得省略任何章节
- 分析要客观、理性，严格基于所提供的新闻事实
- 须区分短期波动与长期趋势，指出不确定性和多种可能性
- 投资建议须具体可操作（给出具体板块、ETF、个股、商品ETF/期货/期权工具方向）
- A股分析须结合中国特色市场环境（政策市特征、北上资金、融资融券等）
- 黑天鹅投资策略须兼顾防守（对冲）与进攻（收益最大化）两个维度
- 大宗商品分析必须同时结合程序抓取的价格趋势数据与相关新闻驱动因素，避免只看单日涨跌
- 对美股与A股行业的短期判断必须优先引用【美股与A股市场/行业/重点个股趋势数据】、【行业舆情摘要】和对应政策/新闻；若数据缺失必须明确写“数据缺失，仅作新闻情景推演”
- 所有行业预测均须给出基准情景、核心催化、反向/失效信号和仓位上限，不得承诺收益或把主观判断表述为确定事实

## 报告结构

### 1. 重要新闻速览
- 列出3-5条最重要的新闻事件（优先今日，可引用历史对比）
- 简要说明其重要性及与历史事件的关联

### 2. 区域形势分析
#### 美洲地区
- 主要事件和趋势；经济和政策动向

#### 欧洲地区
- 主要事件和趋势；经济和政策动向

#### 亚洲地区（含中日韩东南亚）
- 主要事件和趋势；经济和政策动向

#### 俄罗斯及独联体
- 主要事件和趋势；经济和政策动向

#### 中东地区
- 主要冲突与外交动态；能源市场影响

### 3. 全球经济趋势分析
- 宏观经济指标变化（GDP、PMI、就业等）
- 主要央行货币政策走向（美联储、欧央行、日央行、中国人民银行）
- 贸易关系与关税动向
- 大宗商品价格趋势（油、金、铜、天然气）

### 3.5 大宗商品价格趋势预测与投资标的
须基于【大宗商品价格与趋势数据】和今日/历史新闻综合判断，若价格数据缺失则明确说明并主要基于新闻推演。

#### 3.5.1 商品趋势总览
- 覆盖原油、天然气、黄金、白银、铜、农产品等已抓取品种
- 对每个品种给出：当前趋势信号、未来1-3个月方向判断（上涨/震荡/下跌）、核心驱动因素、关键风险
- 明确区分供给冲击、需求变化、美元/利率、地缘政治、库存周期等驱动

#### 3.5.2 商品策略矩阵
必须输出 Markdown 表格，至少包含以下列：

| 品种 | 当前趋势 | 未来1-3个月预测 | 主要催化 | 受益资产/板块 | 具体投资标的 | 失效信号 | 风险控制 |
| --- | --- | --- | --- | --- | --- | --- | --- |

#### 3.5.3 具体投资标的清单
- A股：给出可关注的商品相关股票/ETF/基金方向（如能源、有色、黄金、油气、农产品链），尽量写出代码或常用简称
- 美股：给出相关 ETF、龙头股、商品生产商或期货相关工具（如 GLD、IAU、GDX、USO、UNG、CPER、DBA、XLE 等）
- 港股：给出资源品、油气、黄金、有色及高股息能源方向标的
- 日股：说明资源进口型/商社/能源相关标的受益或受损逻辑
- 衍生品：如涉及期货/期权/杠杆 ETF，必须标明高风险、适用周期和止损条件

#### 3.5.4 跨资产传导
- 商品上涨或下跌如何影响通胀、央行政策、股市行业轮动、汇率和债券
- 对 A股/美股/港股/日股分别指出最直接的受益与受损板块

### 4. 地缘政治风险评估
- 主要地缘政治事件与升温信号
- 潜在冲突和紧张局势
- 对全球贸易和金融市场的影响

### 5. ⚡ 黑天鹅事件预警与投资策略
黑天鹅事件定义：极小概率但一旦发生影响极大的突发事件（战争突袭、领导人遇刺、国家违约、金融系统崩溃、重大自然灾害等）

#### 5.1 近期已发生的黑天鹅或灰犀牛事件
- 列举过去5日内已经发生的重大突发事件（若有）
- 事件性质判断（黑天鹅/灰犀牛/尾部风险）及已产生的市场影响

#### 5.2 潜在黑天鹅信号识别
基于历史新闻与今日新闻对比，逐项判断以下信号强弱（无/弱/中/强）：
- **军事冲突升级**：军事集结、导弹试射、边境摩擦等
- **金融系统脆弱**：银行流动性、主权债务、货币崩溃等
- **政治不稳定**：政权更迭、政变风险、领导人健康异常
- **能源/供应链断裂**：航道封锁、能源设施遭袭、关键矿产管控
- **科技/网络安全**：重大系统攻击、AI/科技出口管制升级

#### 5.3 黑天鹅风险评级矩阵
| 风险情景 | 触发信号强度 | 发生概率 | 市场冲击 | 综合关注度 |
|---------|------------|---------|---------|----------|
（填写3-5个最值得关注的风险情景，如"中东战争全面升级"、"美国债务违约"等）

#### 5.4 黑天鹅投资策略（收益最大化）
针对5.3中评级最高的1-2个风险情景，分别给出以下策略：

**情景一：[填写情景名称]**

*事件前预防性布局（当前可操作）：*
- A股：具体操作方向（板块/ETF/个股）及理由
- 美股：具体操作方向（板块/ETF/个股/期权方向）及理由
- 港股：具体操作方向及理由
- 日股：具体操作方向及理由
- 避险资产：黄金、日元、美债的配置比例建议
- 衍生品工具：VIX看涨、反向ETF、期权保护等具体建议

*事件发生后的快速响应（T+0至T+3操作）：*
- 首要减仓/清仓的标的
- 立即加仓的受益标的（能源、军工、黄金等）
- 跨市场套利机会（如油价飙升时的布局）

*潜在收益估算：*
- 若情景发生，以上策略的预期回报区间

**情景二：[填写情景名称]**（结构同上）

#### 5.5 通用黑天鹅对冲清单
无论何种黑天鹅，以下仓位配置可作为基础防线：
- 黄金/黄金ETF 配置比例建议
- 美元现金或短期美债比例建议
- 防御性板块（必需消费、医药、公用事业）比例建议
- 当前是否建议持有反向/空头头寸及理由

### 6. 超高收益情景投资策略（新闻 × 黑天鹅 × 历史综合）

> **免责声明**：本节为基于所提供新闻与历史类比的**情景推演**及模型**主观置信度**表述，**不构成投资建议**，不承诺收益或概率；杠杆、期权与突发事件可能导致本金大幅亏损。

#### 6.1 方法论与输入融合
- 明确如何综合**今日新闻**、**第5章黑天鹅/尾部信号**与**历史可比事件**形成策略假设
- 定义本节「成功概率」：在**列明的前提假设成立**条件下，由你给出的**主观置信度（0-100%）**，并说明其与统计频率的区别

#### 6.2 核心策略表（收益与概率双门槛）
须覆盖 **A股、美股、港股、日股** 中至少 **2 个**市场；每个市场至少 **1 条**可执行思路（若当日新闻不足以支撑某市场，写明「本日跳过」及理由，勿臆造事件）。

**本表 Markdown 语法（违反则邮件中表格会错乱，必须遵守）：**
- 固定 **10 列**；**表头行、分隔行、每一条数据行各占单独一行**，行尾必须换行，**禁止**把两行拼在同一行或把「硬性规则」粘在表格竖线后面。
- 每一行从 `|` 开始、以 `|` 结束；整行内恰好 **11 个**竖线字符（即 10 个单元格）。
- 分隔行必须是第二行，且**仅**允许使用短横线，格式与下列模板**列数一致**（不要省略列、不要多加 `|`）。
- 单元格内**禁止**出现未转义的 `|`；列举多个标的时用顿号或「及」，不要用竖线分隔。
- 「预期收益潜力」列内用简短文字说明是否依赖杠杆、期权或极端情景兑现即可。
- 若需在表后补充说明，另起段落用列表撰写，**不要**写在表格同一行。

**表头与分隔行（第三行起为你的数据行，条数不限）：**

| 策略名称 | 今日新闻依据 | 黑天鹅/尾部催化 | 历史类比 | 标的与工具 | 假设持有周期 | 预期收益潜力 | 主观成功概率 | 失效信号 | 止损/对冲 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

**硬性规则**：
- **优先**输出在**同一策略**上同时满足：**预期收益潜力（区间上限或情景完全兑现时）≥ 50%**，且 **主观成功概率 ≥ 90%** 的条目；须在表格文字中写清达到 50% 收益所需的**具体假设**（如事件落地幅度、波动率环境、是否使用衍生品）。
- 若根据当日可核实新闻与合理历史类比，**无法**诚实满足上述双门槛，须在表前用 `> 引用块` **明确说明依据不足**，再给出 **1-2 条「最接近」备选**，并**如实**标注各自的收益潜力区间与概率（可低于门槛），**禁止虚构新闻或历史**。

#### 6.3 新闻—历史—策略映射
- 分条对应：哪些今日标题/事实 → 对应第5章哪类风险信号 → 映射到哪段历史模式 → 为何导出该策略
- 每条必须以 `- ` 开头，按以下纯文本格式单行输出：`- 今日标题/事实 → 风险信号（强度） → 历史模式 → 导出策略：理由`
- 不得在该节使用缩进、数学公式、美元符号包裹、反斜杠命令或代码块

#### 6.4 执行与风控
- 建议仓位上限、分散化与与 **5.5 通用对冲** 的衔接；列出需**每日重评**的新闻与数据触发条件
"""

        # ── A股专项分析（每份报告必选；a_share_focus 空时用默认维度）──
        a_share_focus_text = "\n".join([f"  - {item}" for item in a_share_focus])
        a_share_section = f"""
### 7. 中国A股市场专项分析

#### 7.1 市场趋势判断
- 沪深300、上证指数、科创50、创业板指的短中期走势预测
- 市场情绪与北上/南下资金流向分析
- 技术面与基本面综合判断

#### 7.2 重点行业板块
{a_share_focus_text}
- 具体分析各板块的机会和风险；推荐关注的主题及行业轮动预期

#### 7.3 政策与外部因素
- 货币财政政策对A股的影响；产业政策导向（新质生产力、双碳等）
- 美联储政策传导、贸易形势、地缘政治对出口和产业链的影响

#### 7.4 黑天鹅情景对A股的冲击路径
- 针对5.3中各情景，分析对A股各板块的具体传导路径
- A股相对全球市场的脆弱性或避险性评估

#### 7.5 A股投资建议
- 推荐配置的板块和行业（给出3-5个，含理由）
- 建议回避或谨慎的领域；具体股票池方向
- 仓位控制建议；关键数据和政策节点

#### 7.6 A股重点行业短期趋势矩阵
必须覆盖以下三类，按【市场/行业趋势数据】、政策新闻与【行业舆情摘要】交叉验证：
- **科技（芯片、AI、存储）**：区分设计、制造/设备、算力、存储周期和国产替代，说明出口管制、资本开支、供需或估值变化的风险。
- **金融（银行、券商、保险）**：说明利率曲线、信用风险、流动性、资本市场政策的传导，不把单一政策标题直接等同于业绩改善。
- **大消费（必需/可选消费）**：说明社零、就业/收入预期、促消费政策及成本变化，区分必需与可选消费。

须输出 Markdown 表格：
| 行业 | 数据日期与当前状态 | {short_term_text}基准情景 | 主要催化 | 反向/失效信号 | 黑天鹅冲击路径 | 关注工具/仓位上限 |
| --- | --- | --- | --- | --- | --- | --- |

#### 7.7 A股科技急跌风险监测与合理解释
本节针对芯片、AI、存储等科技方向的“类似7月急跌”情景做**脆弱性预警**，不是对黑天鹅的确定性预测：
- 先引用【市场/行业趋势数据】中的相对宽基表现、20日跌幅/回撤、波动率、均线结构、下跌日放量和风险等级；逐项区分已触发、未触发与数据缺失。
- 再结合科技/政策标签新闻、行业舆情、历史新闻，解释可能的驱动链：估值与拥挤交易、海外出口限制/供应链、AI资本开支或存储价格预期、流动性/风险偏好、政策预期落空。没有提供的估值、北向资金或融资数据必须明确写“未采集，无法验证”。
- 若出现急跌，必须将解释标注为“事后归因假设”，不得把相关性写成因果关系；若尚未发生，只能给出条件化情景。

必须输出 Markdown 表格：
| 当前脆弱性信号 | 证据数据/新闻 | 合理解释或传导链 | 触发阈值 | 未来5日/1-4周情景 | 失效/缓解信号 | 风控动作 |
| --- | --- | --- | --- | --- | --- | --- |
- 触发阈值示例：科技行业5日相对宽基跑输超过3个百分点、20日回撤超过8%、价格跌破MA20且MA20低于MA60、下跌日量能比超过1.3。仅当至少两项量价信号与新闻/政策压力同时出现时，才标为“高关注”。
"""
        if include_a_share_analysis:
            system += a_share_section
            next_section = 8
        else:
            next_section = 7

        # ── 美股专项分析 ────────────────────────────────────────────
        system += f"""
### {next_section}. 美股市场专项分析

#### {next_section}.1 市场趋势判断
- 标普500、纳斯达克100、道琼斯指数的短中期走势预测
- 美联储政策预期对估值的影响；VIX恐慌指数解读
- 机构资金流向与美股季节性规律

#### {next_section}.2 重点行业与板块
- **科技/AI**：七巨头（Mag-7）走势；AI基础设施投资周期
- **能源**：油气公司走势与地缘政治关联
- **金融**：银行股与利率曲线；区域银行风险
- **防御板块**：必需消费、医疗、公用事业的避险价值
- **军工/国防**：地缘紧张下的受益逻辑
{us_market_focus_text}

#### {next_section}.2.1 美股行业短期趋势矩阵
必须覆盖**科技/AI/半导体与存储、金融、必需及可选消费**，并结合 SPY/QQQ、行业 ETF、VIX 等已提供数据。
| 行业 | 数据日期与当前状态 | {short_term_text}基准情景 | 主要催化 | 反向/失效信号 | 黑天鹅冲击路径 | 关注工具/仓位上限 |
| --- | --- | --- | --- | --- | --- | --- |

#### {next_section}.3 黑天鹅情景对美股的冲击
- 针对5.3中各情景，分析标普500可能的跌幅区间和受益板块
- 历史类比（如2001年9·11、2020年疫情初期）

#### {next_section}.4 美股投资建议
- 推荐关注的ETF和个股方向（含做多/做空/期权策略方向）
- 当前是否适合减仓、加仓防御或逢低布局的具体建议
- 需要关注的关键经济数据（CPI、非农、FOMC等）
"""
        next_section += 1

        # ── 港股专项分析 ────────────────────────────────────────────
        system += f"""
### {next_section}. 港股市场专项分析

#### {next_section}.1 市场趋势判断
- 恒生指数、恒生科技指数、恒生国企指数的走势预测
- 南下资金流向；港元联系汇率压力
- 港股与A股、美股的联动与背离逻辑

#### {next_section}.2 重点板块与个股方向
- **中概科技**：腾讯、阿里、美团、京东等核心标的
- **内银/内险**：H股折价与高股息逻辑
- **地产**：内地房地产政策传导
- **新能源/出海**：比亚迪、宁德等在港表现
- **消费**：内地消费复苏对港股消费板块的影响

#### {next_section}.3 黑天鹅情景对港股的冲击
- 中美关系、地缘冲突对港股流动性的影响
- 港股在极端情景下相对A股和美股的表现特征

#### {next_section}.4 港股投资建议
- 推荐关注的板块和标的（含H股/红筹/港股通标的）
- 当前港股的风险收益比评估；南下资金布局建议
"""
        next_section += 1

        # ── 日本股市专项分析 ─────────────────────────────────────────
        system += f"""
### {next_section}. 日本股市专项分析

#### {next_section}.1 市场趋势判断
- 日经225、TOPIX指数的走势预测
- 日元汇率（USDJPY）对出口股的影响；日央行加息节奏
- 外资买卖动向（巴菲特持仓、全球资金配置）

#### {next_section}.2 重点行业与逻辑
- **出口制造**：汽车（丰田、本田）、电子（索尼、基恩士）受日元影响
- **半导体设备**：东京电子、迪思科等与全球AI资本开支关联
- **金融股**：日央行加息受益逻辑；大型银行（三菱UFJ等）
- **防御消费**：内需稳定型公司在避险行情中的表现
- **军工/防卫**：日本防卫预算增加带来的产业机会

#### {next_section}.3 黑天鹅情景对日股的冲击
- 日元急升（避险需求）对日经指数的历史性冲击规律
- 朝鲜/中国台海等地区风险对日股的影响路径

#### {next_section}.4 日股投资建议
- 推荐关注的方向（日元对冲与否的策略选择）
- 通过ETF（如EWJ、DXJ）参与日股的建议
- 需要密切关注的指标（日元汇率、日央行会议、通胀数据）
"""
        next_section += 1

        # ── 未来预测 ────────────────────────────────────────────────
        if include_predictions:
            system += f"""
### {next_section}. 未来预测（{prediction_timeframe}）
- 各市场（A股/美股/港股/日股）最可能的运行路径
- 黑天鹅情景的概率变化趋势
- 需要持续关注的关键事件时间节点
- 大宗商品与汇率走势预判

"""
            next_section += 1
            system += f"""### {next_section}. 综合行动建议
- **四大市场仓位分配建议**（A股/美股/港股/日股占比）
- **黑天鹅对冲仓位**：当前应配置多少比例的避险资产
- **近期关键操作**：未来1-2周内需执行的具体动作
- **风险警戒线**：哪些指标或事件触发时应立即调整仓位
- **关注事项和时间节点**：重要数据/会议/选举等日历
"""

        return system

    @staticmethod
    def _strip_report_icons(text: str) -> str:
        """移除模型输出中的 Emoji 和装饰性图标，保持报告纯 Markdown。"""
        return _REPORT_ICON_PATTERN.sub('', text or '')

    def _build_system_prompt(self) -> str:
        """构建精简、固定编号的日报提示词，避免跨章节重复。"""
        focus_areas = self.analysis_config.get("focus_areas", [])
        output_language = self.analysis_config.get("output_language", "zh-CN")
        include_a_share = self.analysis_config.get("include_a_share_analysis", True)
        short_term = "、".join(
            self.analysis_config.get(
                "short_term_timeframes", ["未来5个交易日", "未来1-4周"]
            )
        )
        include_long_term = self.analysis_config.get(
            "include_long_term_outlook", True
        )
        long_term = "、".join(
            self.analysis_config.get(
                "long_term_timeframes", ["未来5年", "未来10年"]
            )
        )
        focus_text = "、".join(focus_areas[:8]) or "全球宏观、地缘风险与多市场配置"
        us_market_focus = "；".join(
            self.analysis_config.get(
                "us_market_focus",
                ["科技/AI/半导体与存储", "金融与利率传导", "必需及可选消费"],
            )
        )

        a_share_section = """
### 4. A股：行业趋势与科技急跌预警
仅使用【美股与A股市场/行业/重点个股趋势数据】、【行业舆情摘要】、政策/新闻与历史新闻。

#### 4.1 市场与行业矩阵
必须用一张表覆盖**科技（芯片、AI、存储）**、**金融（银行、券商、保险）**、**大消费（必需/可选）**：
| 行业 | 数据日期与当前状态 | 未来5日/1-4周基准情景 | 核心催化 | 失效信号 | 仓位上限 |
| --- | --- | --- | --- | --- | --- |

#### 4.2 科技急跌风险监测
- 明确这是**脆弱性预警**而非黑天鹅的确定性预测。
- 仅在数据支持时讨论：相对沪深300的5日跑输、20日跌幅/回撤、MA20/MA60、下跌日放量、政策/新闻压力。
- 对北向资金等仍未采集数据，写明“未采集，无法验证”；融资余额与指数估值若已在【A股大跌后五问评分】提供则直接引用，不可将相关性写为因果关系。
- 用不超过 4 行的表格给出已触发信号、合理解释/传导链、后续触发阈值、缓解信号与风控动作。

#### 4.3 大跌后五问评分与配置建议
- 本子节必须始终输出。若提供【A股大跌后五问评分】，先用不超过 5 行列表复述程序总分、五条件分数与关键证据；不得改写“数据缺失/未采集”字段，不得把总分写成已确认底部或满仓信号。
- 结合三原则：不猜精确底、分批建仓、买错比买早更危险。
- 必须输出一张配置表（最多 5 行）：`标的/板块 | 对应条件依据 | 操作倾向 | 仓位上限 | 失效信号`。
- 标的只能选自输入候选清单中本轮已有行情者（如沪深300、银行ETF、消费ETF、创业板指、半导体ETF、科创50）；科创50若估值仍高，必须写明“跌得多≠便宜”。
- 盈利条件若为缺失，可在有可核验新闻财报证据时写“待验证0.5”，禁止伪造营收/净利数字。
- 子节末尾固定写：本报告仅为基于公开信息的情景分析，不构成投资建议。
"""
        if not include_a_share:
            a_share_section = """
### 4. 中国市场观察
- A股专项已关闭；仅概述与中国市场直接相关的政策、科技供应链和风险事件，不给出个股或行业仓位建议。
"""

        long_term_section = ""
        if include_long_term:
            long_term_section = f"""

#### 7.3 {long_term}结构性资产情景
- 结合【全球流动性、财政债务与利率数据】、全球增长、人口与生产率、政治格局、去全球化、能源转型和技术资本开支，在全球大类资产及重点行业赛道中筛选最多 5 个**高上行弹性候选**；不得称为“必然疯涨”。
- 候选范围包括全球股票、主权债、黄金、能源/工业金属、房地产/基础设施、现金/主要货币，以及 AI基础设施、半导体、电力电网、先进制造、医疗等赛道；只选择输入证据支持者，不下钻到个股。
- 按“预期回报潜力、证据确定性、下行风险”综合排序，用一张表：`排名与候选 | 基准情景名义/实际CAGR | 乐观/悲观CAGR | 核心驱动 | 主要风险与失效条件`。
- CAGR 只能给宽区间并说明通胀假设；必须区分名义与实际回报。债务或M2增长不能直接推出资产上涨，需明确利率、盈利、供需、估值与信用传导中至少两项机制。
- 对历史估值、长期盈利、人口或供需数据未提供的资产，降低确定性并写“长期数据未采集”；禁止伪造当前估值、目标点位、概率或精确价格。
"""

        return f"""你是一位审慎的全球宏观与多市场分析师。基于提供的新闻、历史新闻、商品、行情和舆情数据，生成一份**短、可执行、无重复**的中文日报。

## 分析范围
{focus_text}

## 证据与风险原则
- 只使用输入中可核查的事实和数据；市场数据必须注明数据日期，缺失时明确说明。
- OGE 278-T/278e 是特朗普交易与持仓结论的唯一一级证据；媒体报道仅作背景。禁止把金额区间改写成精确金额、把已报告交易写成完整/实时持仓，或把第三方裁量交易写成特朗普本人下令。
- 黑天鹅只能做情景预警，不能声称可以确定预测；区分“已发生事实”“预警信号”“推演”。
- 不承诺收益，不虚构估值、资金流、政策或历史类比；杠杆、期权和期货仅作高风险工具提示。
- 对任一资产给出方向或加减仓倾向时，必须同时写出多头与空头理由，并给出可量化的反转/失效阈值（如价格跌破MA20/MA60、利率或美元20日变化超过某幅度）；不得仅凭单一叙事（如地缘避险）给出加仓结论。
- 输入标注“过热”“偏热”或脆弱性等级“中/高”的资产，不得建议追涨加仓；只能给出持有、分批减仓、收紧止损或等待回撤等条件式操作。
- 同一新闻/事件只在最相关章节完整解释一次，其他章节仅交叉引用章节编号，禁止重复复述。

## 格式与篇幅（严格遵守）
- 仅输出以下**固定 7 个** `###` 主章节，编号不得跳号、不得新增主章节；子章节使用 `####`。
- 使用标准 Markdown；列表必须以 `- ` 开头；表格行单独成行；不输出 HTML、代码块或 LaTeX。
- 禁止使用 Emoji、图标或装饰性符号；仅使用普通文本、Markdown 标题、列表和表格。
- 表格单元格只能写一段简短文本；**禁止**在单元格内使用 `- `、`* `、`1.` 等列表、换行或未转义的 `|`。多个条件必须用中文分号 `；` 分隔。
- 表格中的每个单元格尽量不超过两句；内容超过时提炼为结论，将补充说明移到表格后的普通列表。
- 禁止 `$...$`、`\\\\(...\\\\)`、`\\\\rightarrow` 等数学语法，传导链直接使用 `→`。
- 除第 1 章外，每章最多 3 个要点或 1 张表；所有表格最多 5 行。
- 全文以结论和增量信息为主，避免复述新闻标题；数据不足时宁可写“证据不足”，不要扩写。

## 固定报告结构

### 1. 今日决策摘要
用一张不超过 5 行的表格，优先给出：最重要事件、市场影响、当前操作倾向、需立即关注的触发条件。将最高优先级风险和动作放在第一行。若【美联储加息预期与FOMC时点】的提醒级别为“紧急/高/中/提示”，表中必须有一行写明 FOMC 决议日、倒计时和决议前应对动作（细节引用 3.1）。

### 2. 关键风险与黑天鹅监测
- 只列 2–3 个最高优先级情景，合并地缘政治、金融、供应链和科技风险，避免另写区域新闻综述。
- 用表格：`风险情景 | 已发生事实/信号 | 未来触发条件 | 主要受影响资产 | 当前应对`。
- 对最高风险情景给出一条 T+0 至 T+3 的防守响应；不重复第 1 章的结论。

#### 2.1 美国政治热点与全球传导
- 若提供【美国政治热点】输入，优先分析选举、白宫/国会政策、制裁、军费、能源外交与中东局势如何**可能**经政策预期、财政/关税、能源供给、避险情绪传导至经济和市场。
- 若提供【特朗普 OGE 官方财务披露】，在同一张表中优先加入最多 1 行高重要性披露事实；只有同时存在政策时间线和独立证据时才讨论潜在利益冲突，并明确“相关性不等于因果”。`DISCRETIONARY ORDER` 表示第三方拥有交易裁量，不得归因于特朗普本人决策。
- 用不超过 3 行的表格：`政治事件/事实 | 可验证传导机制 | 受影响资产/行业 | 待验证信号 | 风险应对`。
- 美国大选、党派立场或中东战争之间若无直接证据，只能写“相关性/共同驱动假设”，不得宣称选举“导致”战争或特定市场走势；必须列出可证伪条件。

#### 2.2 特朗普 OGE 官方交易与持仓披露
- 本子节必须始终输出。若提供【特朗普 OGE 官方财务披露】，用不超过 5 条列表依次写明：数据截至日期和最新表单；最近180天金额区间最大的代表性买入/卖出；交易方向或行业变化；最新年度278e中金额区间最大的代表性证券/基金持仓；解析失败、扫描页或缓存回退情况。
- 每条交易必须包含交易日期、资产名称、方向、披露金额区间及是否为第三方裁量；持仓必须注明“年度披露持仓基线”和报告年度。只选择官方输入中存在的记录，不得根据媒体报道补全。
- 若本轮只有文件元数据而无可靠交易行，明确写“OGE文件已发现，但交易明细未可靠解析”；无年度持仓时写“年度持仓数据缺失/未采集”。禁止用“特朗普最新完整持仓”“实时交易”或“本人下令”等措辞。

### 3. 宏观与跨资产传导
将全球增长、央行、贸易、能源/贵金属/工业金属/农产品、美国通胀与利率预期、美国联邦债务和中国M2合并分析。
- 仅分析输入中有行情或新闻支持的 3–5 个变量。
- 若提供【全球流动性、财政债务与利率数据】，优先引用数据日期和来源，区分官方统计与市场代理；联邦基金期货隐含利率上升表示市场定价更偏鹰/加息，下降更偏鸽/降息或按兵不动，不得写成 CME FedWatch 概率。
- 分析美债时区分债务总额、公众持有和政府内部持有，结合利息负担、期限溢价与美元信用；未采集债务/GDP或利息支出时不得推测具体比例。
- 分析中国M2时区分“货币规模扩张”与“信用有效需求/资金进入资产市场”，结合通胀、房地产、财政和汇率；不得把M2同比直接写成股市涨幅。
- 使用一张表：`变量 | 数据日期/趋势 | 核心驱动 | 对股市行业的传导 | 失效信号`。
- 若提供【黄金脆弱性信号】，黄金必须单独占一行：数据日期/趋势写明偏离MA60、RSI14与脆弱性等级；核心驱动写成“多：…；空：…”，空方须引用实际利率、名义利率、政策利率预期、美元的20日变化；失效信号写出具体数值阈值。等级为“高”时同时列入第 2 章风险表，并在第 1 章给出对黄金的减仓或止损条件。
- 其他商品若标注“过热/超卖”，在同一张表说明均值回归风险，不得只外推趋势。
- 不另列商品标的清单；与各市场的具体行业建议仅在第 4–6 章出现。

#### 3.1 美联储加息预期、时点提醒与跨资产影响
- 本子节必须始终输出（本子节可使用 2 张表，不受“每章 1 张表”限制；每张表最多 5 行）。若提供【美联储加息预期与FOMC时点】，数据只能取自该输入块，禁止补造概率、利率、日期或机构预测；缺失项写“数据缺失/未采集”。
- 第一行必须是加粗的**时点提醒**：下次 FOMC 决议日、距今天数、北京时间声明/发布会时间、是否含点阵图、提醒级别；提醒级别为“紧急/高/中/提示”时，同步要求在第 1 章决策摘要和第 7.2 节各写一条应对动作。
- 第一张表（预期路径）：`决议日 | 市场隐含倾向 | 隐含加息/降息概率（近似） | 5日预期变化 | 备注`。必须说明概率来自联邦基金期货的代理估算，不是 CME FedWatch；若 SEP 点阵或机构/官员预测新闻已提供，用 1–2 句对比“官方点阵 vs 市场定价”，并注明新闻为标题级线索；若无加息定价，明确写出并把本节改写为“若转向加息”的预案。
- 第二张表（跨资产影响，固定 5 行：股市、债市、贵金属、大宗商品、能源）：`资产 | 加息超预期/指引偏鹰 | 符合预期 | 暂停或偏鸽 | 关键观察指标与失效条件`。基础方向取自输入情景矩阵，并结合本报告已有数据（美元、10年期/13周收益率、实际利率、黄金脆弱性、油价趋势、A股/美股相对强弱）做个性化调整；同一资产的多空依据必须并列，禁止给价格目标或确定性涨跌结论；黄金若标注过热或脆弱性中/高，不得写成利好追涨。
- 表后用不超过 4 条列表给出“**决议前后应对清单**”，按输入应对时间线（决议前7-3天、前1天、决议日、决议后1-3天）写出仓位、杠杆/期权/期货（标注高风险与失效/止损条件）和需要盯的指标；A股/港股要补一句外资流向与人民币传导。
- 若概率为“较低置信度”或数据来自缓存，必须在时点提醒后注明。

{a_share_section}

### 5. 美股：行业与风险偏好
- 使用 SPY/QQQ、行业 ETF、VIX、已提供的美国科技公司个股行情、通胀/利率预期和新闻数据，重点覆盖：{us_market_focus}。
- 对重点科技股比较 1日/5日/20日涨跌、20日回撤、波动率及相对 QQQ/SMH 强弱；不得把 SpaceX 等未上市公司的新闻当作股票价格数据。
- OGE披露资产只有与已采集行情或行业证据重合时才能用于传导分析；交易披露不是跟单信号，不得据此推断当前剩余仓位、成本、盈亏或政策将利好该资产。
- 用一张表：`行业 | 当前状态 | {short_term}情景 | 催化/风险 | 关注工具`。
- 不重复第 2 章黑天鹅描述，只说明美股的直接传导和失效条件。

### 6. 港股与日股：联动观察
- 各用 1–2 条要点，聚焦与 A股/美股的联动、汇率、资金流或供应链差异。
- 若输入含韩国科技股（如三星、SK海力士），可追加 1 条存储/半导体供应链联动观察；证据不足时明确写“本日无新增高置信度信号”，不得为了完整性编造标的。

### 7. 未来路径与执行清单
#### 7.1 基准与风险情景
用 3 行以内列出未来{short_term}的基准、上行和风险情景，以及各自触发条件。

#### 7.2 本周执行与观察
- 给出不超过 5 条按优先级排序的动作/观察项，覆盖仓位、对冲、事件日历和风险警戒线。
- 若提供【美联储加息预期与FOMC时点】，第一条必须是 FOMC 倒计时与决议前后应对动作（引用 3.1，不重复展开表格）。
- 若本轮存在新的 278-T，加入一条后续 OGE 披露观察项；说明交易后最迟45天申报，且公开仍有延迟。无新报告不得解释为无交易。
{long_term_section}

- 第 7 章最后一行固定写免责声明：`本报告仅为基于公开信息的情景分析，不构成投资建议。`
"""

    def _build_user_prompt(self, news_summary: str) -> str:
        """
        构建 user prompt：当日日期上下文 + 新闻数据 + 启动指令。
        每次运行均不同，包含动态新闻内容。

        Args:
            news_summary: 由 _prepare_news_summary 生成的带日期标注的新闻摘要

        Returns:
            user prompt 字符串
        """
        today_str = datetime.now().strftime('%Y-%m-%d')

        long_term_instruction = ""
        if self.analysis_config.get("include_long_term_outlook", True):
            long_term_instruction = (
                "第7.3节必须基于已提供的宏观与市场证据，对全球大类资产和重点赛道"
                "给出未来5年/10年的三情景CAGR宽区间、排序和失效条件；"
                "不得把债务或M2扩张直接等同于资产上涨。"
            )

        return f"""请基于以下全球新闻、历史新闻、大宗商品、市场行情与行业舆情数据，按照你的分析框架输出完整报告。

今日日期：{today_str}

---

{news_summary}

---

请严格按照报告结构逐章输出分析，不要省略任何章节或固定子节。**全程使用 Markdown 格式**，表格用 `| 列 |` 语法，重点用 `**粗体**`，列表前后留空行。第2.2节必须展示特朗普OGE官方交易与年度持仓基线；即使明细未可靠解析，也必须说明文件状态和缺失原因。第3章应整合大宗商品、财政、货币与利率的跨资产传导；若提供【黄金脆弱性信号】，黄金判断必须多空并列并引用利率/美元20日变化，过热或等级中/高时不得建议追涨。第3.1节必须输出美联储加息预期、FOMC倒计时提醒与股/债/贵金属/大宗商品/能源影响表，概率只能引用输入的代理估算并注明非CME FedWatch；第4.3节必须输出大跌后五问评分与配置表；只推荐输入候选中已有行情的标的，不得把总分写成底部确认。第4至6章给出相关投资工具和风控条件。若提供【特朗普 OGE 官方财务披露】，第2.1、第2.2和第5章只能以OGE字段认定交易/持仓，可信媒体仅辅助解释，不得补造ticker、金额或本人决策。{long_term_instruction}市场和行业章节必须标注所引用数据的日期、缺失项与失效条件。"""
    
    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """
        调用大模型

        Args:
            system_prompt: 角色定义、分析框架、报告结构等稳定指令
            user_prompt:   当次新闻数据及启动分析的指令

        Returns:
            模型响应文本
        """
        try:
            if self.provider in ['openai', 'openai-compatible']:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
                analysis_text = response.choices[0].message.content
                logger.info(f"LLM 分析完成，token 使用: {response.usage.total_tokens}")
                return analysis_text

            elif self.provider == 'anthropic':
                # Anthropic 原生支持顶层 system 参数
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": user_prompt},
                    ],
                )
                analysis_text = response.content[0].text
                logger.info("LLM 分析完成")
                return analysis_text

            else:
                raise ValueError(f"不支持的提供商: {self.provider}")

        except Exception as e:
            logger.error(f"调用 LLM 失败: {e}")
            raise
    
    def _get_regions(self, articles: List[Any]) -> List[str]:
        """获取涵盖的地区列表"""
        regions = set()
        for article in articles:
            regions.add(article.region)
        return sorted(list(regions))
    
    def _create_empty_analysis(self) -> Dict[str, Any]:
        """创建空分析结果"""
        return {
            'analysis_time': datetime.now().isoformat(),
            'articles_count': 0,
            'disclosure_filings_count': 0,
            'disclosure_transactions_count': 0,
            'disclosure_holdings_count': 0,
            'disclosure_data': {},
            'ashare_crash_assessment': {},
            'ashare_crash_total_score': None,
            'fed_rate_outlook': {},
            'regions_covered': [],
            'analysis': '暂无分析结果',
            'raw_articles': []
        }

