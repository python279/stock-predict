"""采集 A 股大跌五问所需的融资余额与指数估值。

融资余额使用东方财富公开接口；指数 PE/PB/分位使用蛋卷估值公开接口。
单源失败只记录错误并尽量回退缓存，不中断日报。
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


class AshareCrashFetcher:
    """融资余额与指数估值采集器。"""

    MARGIN_URL = (
        "https://datacenter-web.eastmoney.com/api/data/v1/get"
    )
    DANJUAN_URL = "https://danjuanfunds.com/djapi/index_eva/dj"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.crash_config = config.get("ashare_crash_assessment", {})
        fetcher_config = config.get("fetcher", {})
        self.enabled = self.crash_config.get("enabled", True)
        self.timeout = self.crash_config.get(
            "timeout_seconds", fetcher_config.get("timeout_seconds", 20)
        )
        self.retry_attempts = self.crash_config.get(
            "retry_attempts", fetcher_config.get("retry_attempts", 2)
        )
        self.retry_delay = self.crash_config.get(
            "retry_delay_seconds", fetcher_config.get("retry_delay_seconds", 3)
        )
        self.margin_lookback_days = int(
            self.crash_config.get("margin_lookback_days", 260)
        )
        self.cache_dir = Path(
            self.crash_config.get("cache_dir", "data/ashare_crash_cache")
        )
        self.snapshot_path = self.cache_dir / "latest_assessment_inputs.json"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": fetcher_config.get(
                    "user_agent", "NewsAnalyzer/1.0"
                ),
                "Referer": "https://data.eastmoney.com/",
            }
        )

    def fetch_inputs(self) -> Dict[str, Any]:
        """抓取五问所需的融资与估值输入；失败时回退最近成功快照。"""
        result = self._empty_result()
        if not self.enabled:
            logger.info("A股大跌五问数据采集未启用")
            return result

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            result["margin"] = self._fetch_margin_series()
            result["valuations"] = self._fetch_danjuan_valuations()
            if result["margin"].get("latest") or result["valuations"]:
                self._save_snapshot(result)
            else:
                raise RuntimeError("融资余额与指数估值均未采集到有效数据")
        except Exception as exc:
            logger.warning("抓取 A 股五问输入失败: %s", exc)
            cached = self._load_snapshot()
            if cached:
                result = cached
                result["stale_cache"] = True
                result.setdefault("errors", []).append(
                    f"本轮官方/公开源不可用，使用缓存: {exc}"
                )
            else:
                result["errors"].append(str(exc))

        logger.info(
            "A股五问输入完成：融资记录 %d 天，估值指数 %d 个，错误 %d",
            len((result.get("margin") or {}).get("series", [])),
            len(result.get("valuations") or []),
            len(result.get("errors") or []),
        )
        return result

    def _empty_result(self) -> Dict[str, Any]:
        return {
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "margin": {
                "latest": None,
                "peak": None,
                "series": [],
                "source": "东方财富融资融券交易明细汇总",
            },
            "valuations": [],
            "errors": [],
            "stale_cache": False,
        }

    def _fetch_margin_series(self) -> Dict[str, Any]:
        url = self.crash_config.get("margin_url", self.MARGIN_URL)
        page_size = min(max(self.margin_lookback_days, 60), 500)
        payload = self._request_json(
            url,
            {
                "reportName": "RPTA_RZRQ_LSHJ",
                "columns": "DIM_DATE,RZYE,RZYEZB,RZJME,RZMRE,LTSZ",
                "sortColumns": "dim_date",
                "sortTypes": "-1",
                "pageNumber": 1,
                "pageSize": page_size,
            },
        )
        rows = ((payload.get("result") or {}).get("data")) or []
        series: List[Dict[str, Any]] = []
        for row in rows:
            balance = self._to_float(row.get("RZYE"))
            if balance is None:
                continue
            series.append(
                {
                    "date": str(row.get("DIM_DATE") or "")[:10],
                    "balance_yuan": balance,
                    "balance_trillion": round(balance / 1e12, 3),
                    "balance_to_float_pct": self._to_float(row.get("RZYEZB")),
                    "net_financing_yuan": self._to_float(row.get("RZJME")),
                    "float_mktcap_yuan": self._to_float(row.get("LTSZ")),
                }
            )
        if not series:
            raise RuntimeError("融资余额接口无有效序列")

        # 接口按日期倒序；评分用时间正序计算变化
        chronological = list(reversed(series))
        latest = chronological[-1]
        peak = max(chronological, key=lambda item: item["balance_yuan"])
        balances = [item["balance_yuan"] for item in chronological]
        latest = {
            **latest,
            "change_5d_pct": self._pct_change(balances, 5),
            "change_20d_pct": self._pct_change(balances, 20),
            "drawdown_from_peak_pct": round(
                (latest["balance_yuan"] / peak["balance_yuan"] - 1) * 100, 2
            )
            if peak["balance_yuan"]
            else None,
            "peak_date": peak["date"],
            "peak_balance_trillion": peak["balance_trillion"],
        }
        return {
            "latest": latest,
            "peak": peak,
            "series": chronological,
            "source": "东方财富融资融券交易明细汇总",
            "data_as_of": latest.get("date"),
        }

    def _fetch_danjuan_valuations(self) -> List[Dict[str, Any]]:
        url = self.crash_config.get("danjuan_url", self.DANJUAN_URL)
        wanted = {
            item.get("danjuan_code"): item
            for item in self.crash_config.get(
                "valuation_indices",
                [
                    {
                        "name": "沪深300",
                        "symbol": "000300",
                        "danjuan_code": "SH000300",
                        "role": "broad",
                    },
                    {
                        "name": "创业板",
                        "symbol": "399006",
                        "danjuan_code": "SZ399006",
                        "role": "growth",
                    },
                    {
                        "name": "科创50",
                        "symbol": "000688",
                        "danjuan_code": "SH000688",
                        "role": "star",
                    },
                ],
            )
            if item.get("danjuan_code")
        }
        response = self._request_json(url, {})
        items = ((response.get("data") or {}).get("items")) or []
        valuations: List[Dict[str, Any]] = []
        for item in items:
            code = item.get("index_code")
            meta = wanted.get(code)
            if not meta:
                continue
            pe = self._to_float(item.get("pe"))
            bond_yield = self._to_float(item.get("bond_yeild"))
            earnings_yield = (1.0 / pe) if pe else None
            erp = (
                earnings_yield - bond_yield
                if earnings_yield is not None and bond_yield is not None
                else None
            )
            valuations.append(
                {
                    "name": meta.get("name") or item.get("name"),
                    "symbol": meta.get("symbol"),
                    "danjuan_code": code,
                    "role": meta.get("role", "broad"),
                    "pe": pe,
                    "pb": self._to_float(item.get("pb")),
                    "pe_percentile": self._to_float(item.get("pe_percentile")),
                    "pb_percentile": self._to_float(item.get("pb_percentile")),
                    "bond_yield": bond_yield,
                    "earnings_yield": (
                        round(earnings_yield, 4) if earnings_yield is not None else None
                    ),
                    "equity_risk_premium_proxy": (
                        round(erp, 4) if erp is not None else None
                    ),
                    "eva_type": item.get("eva_type"),
                    "value_date": item.get("date"),
                    "source": "蛋卷基金指数估值",
                    "note": (
                        "股债收益差代理=1/PE-bond_yield；bond_yield为蛋卷给定值，"
                        "不是中金股权风险溢价口径"
                    ),
                }
            )
        if not valuations:
            raise RuntimeError("蛋卷估值接口未匹配到配置指数")
        return valuations

    def _request_json(
        self, url: str, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        for attempt in range(self.retry_attempts):
            try:
                response = self.session.get(
                    url, params=params or None, timeout=self.timeout
                )
                if response.status_code == 429:
                    raise RuntimeError("HTTP 429，本轮停止该数据源请求")
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as exc:
                if attempt == self.retry_attempts - 1:
                    raise RuntimeError(f"请求失败: {exc}") from exc
                time.sleep(self.retry_delay)
        return {}

    def _save_snapshot(self, result: Dict[str, Any]) -> None:
        temporary = self.snapshot_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.snapshot_path)

    def _load_snapshot(self) -> Optional[Dict[str, Any]]:
        if not self.snapshot_path.exists():
            return None
        try:
            return json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("读取 A 股五问缓存失败: %s", exc)
            return None

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        try:
            if value in {None, "", "-", "."}:
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _pct_change(values: List[float], periods: int) -> Optional[float]:
        if len(values) <= periods or values[-periods - 1] == 0:
            return None
        return round((values[-1] / values[-periods - 1] - 1) * 100, 2)
