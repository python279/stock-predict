"""美联储加息预期、FOMC 时点提醒与跨资产情景。

数据来源（均为公开免密钥）：
- 纽约联储 EFFR 接口：有效联邦基金利率与官方目标区间；
- 美联储官网 FOMC 日历（失败时回退配置中的会议日期）；
- Yahoo 各月联邦基金期货（ZQ{月份代码}{年份}.CBT），用于推导各次会议的市场隐含利率；
- FRED 公开 CSV 的 SEP 中位数点阵（可选，失败仅标注缺失）；
- 本轮已抓取新闻中与美联储利率路径相关的标题。

隐含加息概率由月度期货按 CME 常用的"会议当月加权"思路近似推导，不是
CME FedWatch 官方概率；报告必须标注为代理估算。单源失败只记录错误并回退缓存。
"""

from __future__ import annotations

import calendar
import json
import logging
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

MONTH_CODES = "FGHJKMNQUVXZ"
MONTH_NAMES = {name.lower(): idx for idx, name in enumerate(calendar.month_name) if name}
MONTH_NAMES.update(
    {name.lower(): idx for idx, name in enumerate(calendar.month_abbr) if name}
)

FED_PATTERN = re.compile(
    r"\bfed\b|federal reserve|fomc|\bpowell\b|美联储|联储|鲍威尔"
)
HAWKISH_TERMS = (
    "rate hike", "raise rates", "raising rates", "hike rates", "tighten",
    "hawkish", "rate increase", "higher for longer", "加息", "鹰派", "收紧",
)
DOVISH_TERMS = (
    "rate cut", "cut rates", "cutting rates", "dovish", "ease policy",
    "pause", "hold rates", "降息", "鸽派", "暂停加息", "按兵不动",
)
TOPIC_TERMS = (
    "rate path", "dot plot", "interest rate", "policy rate", "利率决议",
    "点阵图", "利率路径", "利率",
)

# 历史常见传导方向：仅作情景框架，必须结合当时市场已定价程度调整，不是预测。
SCENARIO_MATRIX: List[Dict[str, str]] = [
    {
        "scenario": "加息且指引偏鹰（超出定价）",
        "equities": "估值承压，成长/科技/高杠杆领跌；金融短期相对抗跌但信用担忧上升；A股/港股受外资流出与美元走强压制",
        "bonds": "短端收益率上行、价格下跌，曲线趋平；长端取决于通胀预期与期限溢价",
        "precious_metals": "实际利率与美元上行，金银承压；已过热时回撤放大",
        "commodities": "美元走强与需求预期下修，工业金属/农产品承压",
        "energy": "需求预期下修压制油气，但供给冲击主导时影响减弱；美元计价成本上升",
    },
    {
        "scenario": "加息符合预期且指引中性（已被定价）",
        "equities": "事件前波动放大，落地后可能出现买预期卖事实或解除不确定性反弹；行业分化取决于利率路径措辞",
        "bonds": "收益率窄幅波动，关注缩表与点阵图措辞对期限溢价的影响",
        "precious_metals": "区间震荡为主，方向取决于实际利率和美元的边际变化",
        "commodities": "回到供需基本面主导，美元为次要变量",
        "energy": "以库存、OPEC 供给与地缘因素为主，利率影响较小",
    },
    {
        "scenario": "暂停或指引偏鸽（低于定价）",
        "equities": "估值压力缓解，成长/小盘/新兴市场受益；若因增长恶化而转鸽，周期股与盈利预期可能下修",
        "bonds": "收益率下行、价格上涨，曲线陡峭化；信用利差需同步观察",
        "precious_metals": "实际利率与美元回落利好金银，但需防止鸽派已被提前定价",
        "commodities": "美元走弱提供支撑；工业品仍受需求预期约束",
        "energy": "美元走弱利好计价，但若转鸽源于衰退担忧，油价不一定上涨",
    },
]

RESPONSE_PLAYBOOK: List[Dict[str, str]] = [
    {
        "phase": "决议前 7-3 天",
        "actions": "核对高估值/高杠杆/长久期敞口占比；明确每个仓位的止损与失效条件；评估是否降低期权、期货与融资杠杆",
    },
    {
        "phase": "决议前 1 天",
        "actions": "避免事件前新增重仓或杠杆；保留现金缓冲；确认保证金与条件单；列出决议后需观察的指标（短端收益率、美元指数、实际利率、VIX）",
    },
    {
        "phase": "决议日（北京时间次日凌晨）",
        "actions": "分声明、点阵图（带*会议）、发布会三阶段观察，不追第一波波动；以 2 年期/13 周收益率与美元的方向校验情景",
    },
    {
        "phase": "决议后 1-3 天",
        "actions": "对照情景表确认实际路径；利率与美元走势与原假设相反时执行止损或降低仓位；会议纪要预计约 3 周后发布",
    },
]


class FedRateOutlookFetcher:
    """采集美联储利率路径预期所需输入。"""

    NYFED_EFFR_URL = "https://markets.newyorkfed.org/api/rates/unsecured/effr/last/5.json"
    FOMC_CALENDAR_URL = (
        "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
    )
    YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
    FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.outlook_config = config.get("fed_rate_outlook", {})
        fetcher_config = config.get("fetcher", {})
        self.enabled = self.outlook_config.get("enabled", True)
        self.timeout = self.outlook_config.get(
            "timeout_seconds", fetcher_config.get("timeout_seconds", 20)
        )
        self.retry_attempts = self.outlook_config.get(
            "retry_attempts", fetcher_config.get("retry_attempts", 2)
        )
        self.retry_delay = self.outlook_config.get(
            "retry_delay_seconds", fetcher_config.get("retry_delay_seconds", 3)
        )
        self.futures_months_ahead = int(
            self.outlook_config.get("futures_months_ahead", 12)
        )
        self.cache_dir = Path(
            self.outlook_config.get("cache_dir", "data/fed_outlook_cache")
        )
        self.snapshot_path = self.cache_dir / "latest_inputs.json"
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": fetcher_config.get("user_agent", "NewsAnalyzer/1.0")}
        )

    # ── 对外入口 ──────────────────────────────────────────────
    def fetch_inputs(
        self, articles: Optional[List[Any]] = None, today: Optional[date] = None
    ) -> Dict[str, Any]:
        """抓取各组件；失败的组件回退最近缓存并记录 stale_components。"""
        today = today or datetime.now().date()
        result = self._empty_result()
        if not self.enabled:
            logger.info("美联储利率预期模块未启用")
            return result

        cached = self._load_snapshot()
        components = {
            "policy_rate": lambda: self._fetch_policy_rate(),
            "meetings": lambda: self._fetch_meetings(),
            "futures": lambda: self._fetch_futures(today),
            "dots": lambda: self._fetch_dots(),
        }
        for key, loader in components.items():
            try:
                value = loader()
            except Exception as exc:
                logger.warning("美联储输入 %s 抓取失败: %s", key, exc)
                result["errors"].append(f"{key}: {exc}")
                value = None
            if value:
                result[key] = value
            elif cached and cached.get(key):
                result[key] = cached[key]
                result["stale_components"].append(key)

        if not result["meetings"]:
            result["meetings"] = self._fallback_meetings()
            if result["meetings"]:
                result["meetings_source"] = "config_fallback"
        result["news"] = self.collect_news(articles or [])
        if any(result.get(k) for k in ("policy_rate", "futures", "meetings")):
            self._save_snapshot(result)
        logger.info(
            "美联储利率预期输入完成：期货合约 %d 个，会议 %d 次，新闻 %d 条，"
            "缓存回退 %s，错误 %d",
            len(result.get("futures") or []),
            len(result.get("meetings") or []),
            len((result.get("news") or {}).get("items", [])),
            result["stale_components"] or "无",
            len(result["errors"]),
        )
        return result

    # ── 政策利率 ──────────────────────────────────────────────
    def _fetch_policy_rate(self) -> Dict[str, Any]:
        data = self._request_json(
            self.outlook_config.get("effr_url", self.NYFED_EFFR_URL), {}
        )
        rows = [
            row for row in data.get("refRates", []) if row.get("type") == "EFFR"
        ]
        if not rows:
            raise RuntimeError("纽约联储 EFFR 返回为空")
        rows.sort(key=lambda row: row.get("effectiveDate", ""))
        latest = rows[-1]
        return {
            "effr": self._to_float(latest.get("percentRate")),
            "effr_date": latest.get("effectiveDate"),
            "target_lower": self._to_float(latest.get("targetRateFrom")),
            "target_upper": self._to_float(latest.get("targetRateTo")),
            "recent_effr": [
                {
                    "date": row.get("effectiveDate"),
                    "rate": self._to_float(row.get("percentRate")),
                }
                for row in rows
            ],
            "source": "纽约联储 EFFR（官方）",
        }

    # ── FOMC 日历 ─────────────────────────────────────────────
    def _fetch_meetings(self) -> List[Dict[str, Any]]:
        html = self._request_text(
            self.outlook_config.get("fomc_calendar_url", self.FOMC_CALENDAR_URL)
        )
        cutoff = (datetime.now().date() - timedelta(days=90)).isoformat()
        meetings = [
            item for item in parse_fomc_calendar(html)
            if item["decision_date"] >= cutoff
        ]
        if not meetings:
            raise RuntimeError("未能从美联储日历页解析出会议日期")
        return meetings

    def _fallback_meetings(self) -> List[Dict[str, Any]]:
        meetings = []
        for item in self.outlook_config.get("fomc_fallback_dates", []) or []:
            if isinstance(item, str):
                decision, has_sep = item.rstrip("*"), item.endswith("*")
            else:
                decision = str(item.get("date", ""))
                has_sep = bool(item.get("sep", False))
            try:
                day = datetime.strptime(decision, "%Y-%m-%d").date()
            except ValueError:
                continue
            meetings.append(
                {"decision_date": day.isoformat(), "has_sep": has_sep}
            )
        return sorted(meetings, key=lambda m: m["decision_date"])

    # ── 联邦基金期货 ──────────────────────────────────────────
    def _fetch_futures(self, today: date) -> List[Dict[str, Any]]:
        contracts: List[Dict[str, Any]] = []
        year, month = today.year, today.month
        for _ in range(self.futures_months_ahead + 1):
            symbol = f"ZQ{MONTH_CODES[month - 1]}{year % 100:02d}.CBT"
            try:
                rows = self._fetch_yahoo_closes(symbol)
            except RuntimeError as exc:
                if "429" in str(exc):
                    logger.warning("联邦基金期货遇到 HTTP 429，本轮停止后续合约请求")
                    break
                logger.warning("联邦基金期货 %s 获取失败: %s", symbol, exc)
                rows = []
            if rows:
                last = rows[-1]
                prev = rows[-6] if len(rows) >= 6 else None
                contracts.append(
                    {
                        "month": f"{year:04d}-{month:02d}",
                        "symbol": symbol,
                        "price": last["close"],
                        "price_date": last["date"],
                        "prev_price": prev["close"] if prev else None,
                        "prev_price_date": prev["date"] if prev else None,
                    }
                )
            month += 1
            if month > 12:
                month, year = 1, year + 1
        return contracts

    def _fetch_yahoo_closes(self, symbol: str) -> List[Dict[str, Any]]:
        data = self._request_json(
            f"{self.YAHOO_CHART_URL}/{quote(symbol, safe='')}",
            {"range": "1mo", "interval": "1d"},
            allow_not_found=True,
        )
        result = ((data.get("chart", {}).get("result") or [None])[0]) if data else None
        if not result:
            return []
        closes = (result.get("indicators", {}).get("quote") or [{}])[0].get(
            "close", []
        )
        rows = []
        for index, timestamp in enumerate(result.get("timestamp") or []):
            close = closes[index] if index < len(closes) else None
            if close is None:
                continue
            rows.append(
                {
                    "date": datetime.fromtimestamp(timestamp, timezone.utc).strftime(
                        "%Y-%m-%d"
                    ),
                    "close": float(close),
                }
            )
        return rows

    # ── SEP 点阵中位数 ────────────────────────────────────────
    def _fetch_dots(self) -> List[Dict[str, Any]]:
        dots: List[Dict[str, Any]] = []
        start = (date.today() - timedelta(days=400)).isoformat()
        for series_id, label in (
            ("FEDTARMD", "SEP 联邦基金利率中位数"),
            ("FEDTARMDLR", "SEP 长期中性利率中位数"),
        ):
            try:
                text = self._request_text(
                    f"{self.FRED_CSV_URL}?id={quote(series_id, safe='')}&cosd={start}",
                    attempts=1,
                )
            except RuntimeError as exc:
                logger.warning("FRED %s 获取失败，跳过点阵: %s", series_id, exc)
                break
            for line in text.splitlines()[1:]:
                parts = line.strip().split(",")
                value = self._to_float(parts[1]) if len(parts) == 2 else None
                if value is not None:
                    dots.append(
                        {
                            "series": series_id,
                            "label": label,
                            "period": parts[0],
                            "value": value,
                        }
                    )
        return dots

    # ── 新闻 ──────────────────────────────────────────────────
    def collect_news(self, articles: List[Any]) -> Dict[str, Any]:
        """从本轮文章中筛选美联储利率路径相关标题（仅标题/摘要级）。"""
        limit = int(self.outlook_config.get("news_limit", 8))
        seen = set()
        items: List[Dict[str, Any]] = []
        hawkish = dovish = 0
        for article in articles:
            title = str(getattr(article, "title", "") or "").strip()
            description = str(getattr(article, "description", "") or "")
            text = f"{title} {description}".lower()
            if not title or title in seen:
                continue
            if not FED_PATTERN.search(text):
                continue
            is_hawkish = any(term in text for term in HAWKISH_TERMS)
            is_dovish = any(term in text for term in DOVISH_TERMS)
            if not (is_hawkish or is_dovish or any(t in text for t in TOPIC_TERMS)):
                continue
            seen.add(title)
            hawkish += 1 if is_hawkish else 0
            dovish += 1 if is_dovish else 0
            published = getattr(article, "published_at", None)
            items.append(
                {
                    "title": title[:160],
                    "source": getattr(article, "source", "") or "未知来源",
                    "published_at": (
                        published.isoformat()
                        if hasattr(published, "isoformat")
                        else str(published or "")
                    ),
                    "url": getattr(article, "url", ""),
                    "stance": (
                        "偏鹰/加息"
                        if is_hawkish and not is_dovish
                        else "偏鸽/降息或暂停"
                        if is_dovish and not is_hawkish
                        else "中性或混合"
                    ),
                }
            )
        items.sort(key=lambda item: item["published_at"], reverse=True)
        return {
            "items": items[:limit],
            "matched_count": len(items),
            "hawkish_titles": hawkish,
            "dovish_titles": dovish,
            "note": "标题/摘要关键词级别的立场判断，仅作舆情参考，不是官员表态的完整解读",
        }

    # ── 通用 ──────────────────────────────────────────────────
    def _request_json(
        self, url: str, params: Dict[str, Any], allow_not_found: bool = False
    ) -> Dict[str, Any]:
        for attempt in range(self.retry_attempts):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                if response.status_code == 429:
                    raise RuntimeError("HTTP 429，本轮停止该数据源请求")
                if allow_not_found and response.status_code == 404:
                    return {}
                response.raise_for_status()
                return response.json()
            except RuntimeError:
                raise
            except (requests.RequestException, ValueError) as exc:
                if attempt == self.retry_attempts - 1:
                    raise RuntimeError(f"请求失败: {exc}") from exc
                time.sleep(self.retry_delay)
        return {}

    def _request_text(self, url: str, attempts: Optional[int] = None) -> str:
        attempts = attempts or self.retry_attempts
        for attempt in range(attempts):
            try:
                response = self.session.get(url, timeout=self.timeout)
                if response.status_code == 429:
                    raise RuntimeError("HTTP 429，本轮停止该数据源请求")
                response.raise_for_status()
                return response.text
            except RuntimeError:
                raise
            except requests.RequestException as exc:
                if attempt == attempts - 1:
                    raise RuntimeError(f"页面请求失败: {exc}") from exc
                time.sleep(self.retry_delay)
        return ""

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        try:
            if value is None or value == "":
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        return {
            "policy_rate": {},
            "meetings": [],
            "meetings_source": "federalreserve.gov",
            "futures": [],
            "dots": [],
            "news": {"items": []},
            "errors": [],
            "stale_components": [],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }

    def _save_snapshot(self, result: Dict[str, Any]) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with open(self.snapshot_path, "w", encoding="utf-8") as file:
                json.dump(result, file, ensure_ascii=False, indent=2)
        except OSError as exc:
            logger.warning("保存美联储输入快照失败: %s", exc)

    def _load_snapshot(self) -> Optional[Dict[str, Any]]:
        try:
            with open(self.snapshot_path, "r", encoding="utf-8") as file:
                return json.load(file)
        except (OSError, ValueError):
            return None


def parse_fomc_calendar(html: str) -> List[Dict[str, Any]]:
    """解析美联储 FOMC 日历页，返回决议日（会议第二天）列表。"""
    soup = BeautifulSoup(html or "", "html.parser")
    meetings: List[Dict[str, Any]] = []
    for panel in soup.select("div.panel.panel-default"):
        heading = panel.select_one(".panel-heading")
        heading_text = heading.get_text(" ", strip=True) if heading else ""
        year_match = re.search(r"(20\d\d)\s+FOMC Meetings", heading_text)
        if not year_match:
            continue
        year = int(year_match.group(1))
        months = panel.select(".fomc-meeting__month")
        dates = panel.select(".fomc-meeting__date")
        for month_el, date_el in zip(months, dates):
            month_text = month_el.get_text(" ", strip=True).lower()
            date_text = date_el.get_text(" ", strip=True)
            if "unscheduled" in date_text.lower():
                continue
            match = re.search(r"(\d{1,2})(?:\s*-\s*(\d{1,2}))?", date_text)
            if not match:
                continue
            month_key = re.split(r"[/\s]", month_text)[0]
            month = MONTH_NAMES.get(month_key)
            if not month:
                continue
            start_day = int(match.group(1))
            end_day = int(match.group(2) or match.group(1))
            decision_month, decision_year = month, year
            if end_day < start_day:
                decision_month = month + 1
                if decision_month > 12:
                    decision_month, decision_year = 1, year + 1
            try:
                decision = date(decision_year, decision_month, end_day)
            except ValueError:
                continue
            meetings.append(
                {
                    "decision_date": decision.isoformat(),
                    "has_sep": "*" in date_text,
                }
            )
    unique = {item["decision_date"]: item for item in meetings}
    return [unique[key] for key in sorted(unique)]


def compute_implied_path(
    effr: float,
    meetings: List[Dict[str, Any]],
    futures_rates: Dict[str, float],
    today: date,
    min_remaining_days: int = 7,
    step: float = 0.25,
) -> List[Dict[str, Any]]:
    """按会议顺序推导市场隐含利率路径与近似加息/降息概率。

    futures_rates: {"YYYY-MM": 隐含月均利率(%)}，即 100-期货报价。
    会议当月剩余天数足够时用加权公式；否则用无会议的下月合约代表会后利率。
    """
    upcoming = [
        item for item in meetings
        if datetime.strptime(item["decision_date"], "%Y-%m-%d").date() >= today
    ]
    meeting_months = {item["decision_date"][:7] for item in upcoming}
    path: List[Dict[str, Any]] = []
    pre_rate: Optional[float] = effr
    for item in upcoming:
        decision = datetime.strptime(item["decision_date"], "%Y-%m-%d").date()
        month_key = decision.strftime("%Y-%m")
        days_in_month = calendar.monthrange(decision.year, decision.month)[1]
        elapsed = decision.day
        remaining = days_in_month - elapsed
        next_key = _next_month_key(decision)
        entry: Dict[str, Any] = {
            "decision_date": item["decision_date"],
            "has_sep": bool(item.get("has_sep")),
            "pre_rate": pre_rate,
            "post_rate": None,
            "change_bp": None,
            "hike_prob": None,
            "cut_prob": None,
            "hold_prob": None,
            "cumulative_bp": None,
            "method": "",
            "confidence": "缺失",
        }
        post: Optional[float] = None
        if pre_rate is not None:
            if remaining >= min_remaining_days and month_key in futures_rates:
                post = (
                    futures_rates[month_key] * days_in_month - pre_rate * elapsed
                ) / remaining
                entry["method"] = "会议当月合约加权"
                entry["confidence"] = "较高"
            elif next_key in futures_rates and next_key not in meeting_months:
                post = futures_rates[next_key]
                entry["method"] = "次月合约（无会议月）"
                entry["confidence"] = "较高"
            elif remaining >= 1 and month_key in futures_rates:
                post = (
                    futures_rates[month_key] * days_in_month - pre_rate * elapsed
                ) / remaining
                entry["method"] = "会议当月合约加权（剩余天数少，噪声大）"
                entry["confidence"] = "低"
        if post is not None and pre_rate is not None:
            change = post - pre_rate
            entry["post_rate"] = round(post, 3)
            entry["change_bp"] = round(change * 100, 1)
            entry["hike_prob"] = round(min(max(change / step, 0.0), 1.0), 3)
            entry["cut_prob"] = round(min(max(-change / step, 0.0), 1.0), 3)
            entry["hold_prob"] = round(
                max(1.0 - entry["hike_prob"] - entry["cut_prob"], 0.0), 3
            )
            entry["cumulative_bp"] = round((post - effr) * 100, 1)
            if abs(change) > step * 1.25:
                entry["method"] += "；隐含变动超过单次 25bp，含更大幅度/多次定价"
            pre_rate = post
        else:
            pre_rate = None
        path.append(entry)
    return path


def evaluate_fed_rate_outlook(
    inputs: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
    today: Optional[date] = None,
) -> Dict[str, Any]:
    """基于采集输入输出利率路径、时点提醒、情景矩阵与应对清单。"""
    config = config or {}
    today = today or datetime.now().date()
    policy = inputs.get("policy_rate") or {}
    effr = policy.get("effr")
    meetings = inputs.get("meetings") or []
    futures = inputs.get("futures") or []
    thresholds = {
        "hike_lean_prob": 0.6,
        "hold_lean_max_prob": 0.25,
        "alert_urgent_days": 1,
        "alert_high_days": 3,
        "alert_medium_days": 7,
        "alert_notice_days": 14,
        "min_remaining_days": 7,
        **(config.get("thresholds") or {}),
    }

    current_rates = {
        item["month"]: round(100.0 - float(item["price"]), 4) for item in futures
    }
    prev_rates = {
        item["month"]: round(100.0 - float(item["prev_price"]), 4)
        for item in futures
        if item.get("prev_price") is not None
    }
    path: List[Dict[str, Any]] = []
    prev_path: List[Dict[str, Any]] = []
    missing: List[str] = []
    if effr is None:
        missing.append("有效联邦基金利率（EFFR）数据缺失/未采集，无法推导隐含加息概率")
    elif not futures:
        missing.append("联邦基金期货数据缺失/未采集，无法推导隐含加息概率")
    elif not meetings:
        missing.append("FOMC 会议日历缺失/未采集")
    else:
        min_days = int(thresholds["min_remaining_days"])
        path = compute_implied_path(
            effr, meetings, current_rates, today, min_days
        )
        if prev_rates:
            prev_path = compute_implied_path(
                effr, meetings, prev_rates, today, min_days
            )
    prev_by_date = {item["decision_date"]: item for item in prev_path}
    for entry in path:
        previous = prev_by_date.get(entry["decision_date"]) or {}
        if entry.get("hike_prob") is not None and previous.get("hike_prob") is not None:
            entry["hike_prob_change_5d_pts"] = round(
                (entry["hike_prob"] - previous["hike_prob"]) * 100, 1
            )
        else:
            entry["hike_prob_change_5d_pts"] = None

    next_meeting = _next_meeting_info(meetings, today, thresholds)
    previous = sorted(
        (m["decision_date"] for m in meetings if m["decision_date"] < today.isoformat())
    )
    recent = [r for r in (policy.get("recent_effr") or []) if r.get("rate") is not None]
    recent_change_bp = (
        round((recent[-1]["rate"] - recent[0]["rate"]) * 100, 1)
        if len(recent) >= 2
        else None
    )
    if next_meeting is None:
        missing.append("未找到未来 FOMC 会议日期")
    lean = _summarize_lean(path, thresholds)
    if not meetings and not path:
        missing.append("会议日历缺失，无法提供加息时间提醒")

    dots = _summarize_dots(inputs.get("dots") or [])
    futures_dates = sorted({item.get("price_date") for item in futures if item.get("price_date")})
    return {
        "as_of": today.isoformat(),
        "policy_rate": policy,
        "previous_meeting_date": previous[-1] if previous else None,
        "recent_effr_change_bp": recent_change_bp,
        "next_meeting": next_meeting,
        "path": path[: int(config.get("max_path_meetings", 6))],
        "lean": lean,
        "dots": dots,
        "news": inputs.get("news") or {"items": []},
        "futures_price_dates": futures_dates,
        "futures_contracts": len(futures),
        "scenario_matrix": SCENARIO_MATRIX,
        "response_playbook": RESPONSE_PLAYBOOK,
        "methodology": (
            "隐含利率=100-月度联邦基金期货报价；按会议顺序拆分会议当月/次月合约，"
            "概率=隐含变动/25bp 的线性近似；代理估算，不是 CME FedWatch 官方概率，"
            "且含期限溢价与流动性噪声"
        ),
        "meetings_source": inputs.get("meetings_source", ""),
        "stale_components": inputs.get("stale_components") or [],
        "errors": (inputs.get("errors") or [])[:6],
        "missing": missing,
    }


def _next_month_key(day: date) -> str:
    year, month = (day.year, day.month + 1) if day.month < 12 else (day.year + 1, 1)
    return f"{year:04d}-{month:02d}"


def _next_meeting_info(
    meetings: List[Dict[str, Any]], today: date, thresholds: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    upcoming = [
        item
        for item in meetings
        if datetime.strptime(item["decision_date"], "%Y-%m-%d").date() >= today
    ]
    if not upcoming:
        return None
    upcoming.sort(key=lambda item: item["decision_date"])
    item = upcoming[0]
    decision = datetime.strptime(item["decision_date"], "%Y-%m-%d").date()
    days = (decision - today).days
    statement_et = datetime(
        decision.year, decision.month, decision.day, 14, 0,
        tzinfo=ZoneInfo("America/New_York"),
    )
    presser_et = statement_et + timedelta(minutes=30)
    shanghai = ZoneInfo("Asia/Shanghai")
    if days <= thresholds["alert_urgent_days"]:
        level = "紧急"
    elif days <= thresholds["alert_high_days"]:
        level = "高"
    elif days <= thresholds["alert_medium_days"]:
        level = "中"
    elif days <= thresholds["alert_notice_days"]:
        level = "提示"
    else:
        level = "常规"
    return {
        "decision_date": item["decision_date"],
        "meeting_start": (decision - timedelta(days=1)).isoformat(),
        "days_until": days,
        "has_sep": bool(item.get("has_sep")),
        "statement_beijing": statement_et.astimezone(shanghai).strftime(
            "%Y-%m-%d %H:%M"
        ),
        "press_conference_beijing": presser_et.astimezone(shanghai).strftime(
            "%Y-%m-%d %H:%M"
        ),
        "minutes_expected": (decision + timedelta(days=21)).isoformat(),
        "alert_level": level,
        "prepare_from": (decision - timedelta(days=7)).isoformat(),
        "later_meetings": [m["decision_date"] for m in upcoming[1:4]],
    }


def _summarize_lean(
    path: List[Dict[str, Any]], thresholds: Dict[str, Any]
) -> Dict[str, Any]:
    valid = [entry for entry in path if entry.get("hike_prob") is not None]
    if not valid:
        return {"label": "数据缺失/未采集", "detail": "无法推导隐含路径"}
    first = valid[0]
    hike_p, cut_p = first["hike_prob"], first["cut_prob"]
    if hike_p >= thresholds["hike_lean_prob"]:
        label = "市场定价倾向下次会议加息"
    elif cut_p >= thresholds["hike_lean_prob"]:
        label = "市场定价倾向下次会议降息"
    elif max(hike_p, cut_p) <= thresholds["hold_lean_max_prob"]:
        label = "市场定价倾向下次会议按兵不动"
    else:
        label = "下次会议定价分歧较大"
    first_hike = next(
        (e["decision_date"] for e in valid if e["hike_prob"] >= 0.5), None
    )
    last = valid[-1]
    return {
        "label": label,
        "next_meeting_hike_prob": hike_p,
        "next_meeting_cut_prob": cut_p,
        "first_hike_meeting_ge_50pct": first_hike,
        "cumulative_bp_to_last": last.get("cumulative_bp"),
        "last_meeting": last["decision_date"],
        "detail": "累计隐含变动为相对当前EFFR的基点数，正值为加息定价",
    }


def _summarize_dots(dots: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not dots:
        return {"available": False, "note": "SEP 点阵数据缺失/未采集"}
    latest: Dict[str, Dict[str, Any]] = {}
    for item in dots:
        key = f"{item['series']}:{item['period']}"
        latest[key] = item
    rows = sorted(latest.values(), key=lambda x: (x["series"], x["period"]))
    return {
        "available": True,
        "items": [
            {
                "label": row["label"],
                "period": row["period"][:4],
                "value": row["value"],
            }
            for row in rows[-6:]
        ],
        "note": "FRED 公开的 SEP 中位数，每季度更新，反映官员预测而非承诺",
    }
