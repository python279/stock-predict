"""A股大跌后五问评分：回撤、杠杆、盈利、估值、外冲。

程序只输出可核验证据与分数；盈利条件默认数据缺失。
总分是赔率改善程度，不是底部确认或满仓信号。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


DEFAULT_THRESHOLDS = {
    "broad_drawdown_full_pct": -15.0,
    "broad_drawdown_half_pct": -7.5,
    "growth_drawdown_full_pct": -35.0,
    "growth_drawdown_half_pct": -17.5,
    "margin_peak_drawdown_full_pct": -15.0,
    "margin_peak_drawdown_half_pct": -8.0,
    "margin_accel_5d_pct": 3.0,
    "pe_percentile_cheap": 0.40,
    "erp_proxy_thick": 0.03,
    "vix_elevated": 25.0,
    "storage_5d_weak_pct": -5.0,
    "rate_20d_hawkish_pts": 0.15,
}


def evaluate_ashare_crash(
    market_data: Optional[Dict[str, Any]] = None,
    crash_inputs: Optional[Dict[str, Any]] = None,
    macro_data: Optional[Dict[str, Any]] = None,
    gold_signals: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """综合行情、融资、估值与外生冲击，输出五问评分。"""
    config = config or {}
    thresholds = {**DEFAULT_THRESHOLDS, **(config.get("thresholds") or {})}
    index_map = config.get(
        "index_symbols",
        {
            "shanghai": "000001",
            "csi300": "000300",
            "chinext": "399006",
            "star50": "000688",
        },
    )
    market_items = {
        item.get("symbol"): item
        for item in (market_data or {}).get("items", [])
        if item.get("symbol")
    }
    crash_inputs = crash_inputs or {}
    valuations = {
        item.get("symbol"): item
        for item in crash_inputs.get("valuations") or []
        if item.get("symbol")
    }
    macro_items = {
        item.get("symbol"): item
        for item in (macro_data or {}).get("items", [])
        if item.get("symbol")
    }

    conditions = [
        _score_drawdown(market_items, index_map, thresholds),
        _score_margin(crash_inputs.get("margin") or {}, thresholds),
        _score_earnings(),
        _score_valuation(valuations, thresholds),
        _score_external(
            market_items, macro_items, gold_signals or {}, thresholds
        ),
    ]
    total = round(sum(item["score"] for item in conditions), 1)
    interpretation = _interpret_total(total)
    candidates = _candidate_universe(market_items, valuations)

    return {
        "fetched_at": crash_inputs.get("fetched_at"),
        "stale_cache": bool(crash_inputs.get("stale_cache")),
        "errors": list(crash_inputs.get("errors") or []),
        "conditions": conditions,
        "total_score": total,
        "max_score": 5.0,
        "interpretation": interpretation,
        "action_bias": interpretation["action_bias"],
        "principles": [
            "不猜精确底：底更像震荡区域，不是可提前验证的单点",
            "分批建仓：用仓位管理替代猜最低点",
            "买错比买早更危险：宽基回撤与个股腰斩不是同一风险量级",
        ],
        "candidates": candidates,
        "scope_note": (
            "推荐范围仅限本轮已采集行情的配置标的；"
            "总分表示赔率改善程度，不构成底部确认或投资建议。"
        ),
    }


def _score_drawdown(
    market_items: Dict[str, Dict[str, Any]],
    index_map: Dict[str, str],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    symbols = {
        "上证指数": index_map.get("shanghai", "000001"),
        "沪深300": index_map.get("csi300", "000300"),
        "创业板指": index_map.get("chinext", "399006"),
        "科创50": index_map.get("star50", "000688"),
    }
    evidence: List[str] = []
    missing: List[str] = []
    broad_hits = 0
    growth_hits = 0
    for name, symbol in symbols.items():
        item = market_items.get(symbol)
        if not item:
            missing.append(name)
            continue
        drawdown = item.get("drawdown_from_high_252d_pct")
        if drawdown is None:
            drawdown = item.get("drawdown_from_ytd_high_pct")
        if drawdown is None:
            missing.append(name)
            continue
        peak = item.get("high_252d") or item.get("ytd_high")
        peak_date = item.get("high_252d_date") or item.get("ytd_high_date")
        evidence.append(
            f"{name}自高点{peak_date or '未知'}({_fmt(peak)})回撤"
            f"{drawdown:.2f}%（数据日{item.get('price_date') or '未知'}）"
        )
        if name in {"上证指数", "沪深300"}:
            if drawdown <= thresholds["broad_drawdown_full_pct"]:
                broad_hits = max(broad_hits, 2)
            elif drawdown <= thresholds["broad_drawdown_half_pct"]:
                broad_hits = max(broad_hits, 1)
        else:
            if drawdown <= thresholds["growth_drawdown_full_pct"]:
                growth_hits = max(growth_hits, 2)
            elif drawdown <= thresholds["growth_drawdown_half_pct"]:
                growth_hits = max(growth_hits, 1)

    if broad_hits >= 2 or growth_hits >= 2:
        score = 1.0
        reason = "宽基或成长指数回撤达到充分阈值"
    elif broad_hits >= 1 or growth_hits >= 1:
        score = 0.5
        reason = "回撤达到半档阈值，但尚未充分"
    elif evidence:
        score = 0.0
        reason = "已采集指数回撤未达阈值"
    else:
        score = 0.0
        reason = "关键指数回撤数据缺失/未采集"

    return {
        "id": 1,
        "name": "跌够了吗",
        "score": score,
        "max_score": 1.0,
        "status": "ok" if evidence else "missing",
        "reason": reason,
        "evidence": evidence,
        "missing": missing,
        "note": "不同指数/个股体感不同，必须先明确买的是哪一类A股",
    }


def _score_margin(
    margin: Dict[str, Any], thresholds: Dict[str, float]
) -> Dict[str, Any]:
    latest = margin.get("latest")
    if not latest:
        return {
            "id": 2,
            "name": "有没有杠杆踩踏",
            "score": 0.0,
            "max_score": 1.0,
            "status": "missing",
            "reason": "融资余额数据缺失/未采集",
            "evidence": [],
            "missing": ["融资余额"],
            "note": "无杠杆踩踏不等于没有下跌风险",
        }

    peak_dd = latest.get("drawdown_from_peak_pct")
    change_5d = latest.get("change_5d_pct")
    evidence = [
        f"融资余额{latest.get('balance_trillion')}万亿元"
        f"（数据日{latest.get('date') or '未知'}）",
        f"相对峰值{latest.get('peak_date') or '未知'}"
        f"({latest.get('peak_balance_trillion')}万亿)回落"
        f"{_fmt(peak_dd)}%",
    ]
    if change_5d is not None:
        evidence.append(f"近5日变化{change_5d:+.2f}%")
    if latest.get("balance_to_float_pct") is not None:
        evidence.append(
            f"融资余额/流通市值{latest['balance_to_float_pct']:.2f}%"
        )

    accelerating = (
        change_5d is not None
        and change_5d >= thresholds["margin_accel_5d_pct"]
    )
    if peak_dd is None:
        score, reason = 0.0, "无法计算相对峰值回落"
    elif accelerating and peak_dd >= -3:
        score, reason = 0.0, "融资余额接近高位且近5日加速上升"
    elif peak_dd <= thresholds["margin_peak_drawdown_full_pct"] and not accelerating:
        score, reason = 1.0, "融资余额较峰值明显回落，未见加速上升"
    elif peak_dd <= thresholds["margin_peak_drawdown_half_pct"]:
        score, reason = 0.5, "融资余额自峰值回落中"
    else:
        score, reason = 0.0, "融资余额仍处高位或回落不足"

    return {
        "id": 2,
        "name": "有没有杠杆踩踏",
        "score": score,
        "max_score": 1.0,
        "status": "ok",
        "reason": reason,
        "evidence": evidence,
        "missing": [],
        "note": "降踩踏风险不等于消除下跌风险",
        "source": margin.get("source"),
    }


def _score_earnings() -> Dict[str, Any]:
    return {
        "id": 3,
        "name": "盈利崩了吗",
        "score": 0.0,
        "max_score": 1.0,
        "status": "missing",
        "reason": "全市场营收/净利汇总数据缺失/未采集",
        "evidence": [],
        "missing": ["沪深两市营收净利", "科创板利润集中度"],
        "note": (
            "程序默认给0分；若新闻有可核验财报证据，报告中可写"
            "「待验证0.5」，不得伪造财报数字"
        ),
    }


def _score_valuation(
    valuations: Dict[str, Dict[str, Any]], thresholds: Dict[str, float]
) -> Dict[str, Any]:
    if not valuations:
        return {
            "id": 4,
            "name": "估值便宜吗",
            "score": 0.0,
            "max_score": 1.0,
            "status": "missing",
            "reason": "指数估值数据缺失/未采集",
            "evidence": [],
            "missing": ["沪深300", "创业板", "科创50"],
            "note": "跌幅不等于便宜；科创高PE时即使深跌也不能自动视为低估",
        }

    evidence: List[str] = []
    cheap_hits = 0
    star_expensive = False
    for symbol, item in valuations.items():
        pe = item.get("pe")
        pe_pct = item.get("pe_percentile")
        erp = item.get("equity_risk_premium_proxy")
        evidence.append(
            f"{item.get('name') or symbol} PE={_fmt(pe)} "
            f"分位={_fmt_pct(pe_pct)} "
            f"股债差代理={_fmt_pct(erp)} "
            f"（{item.get('value_date') or '未知'}）"
        )
        role = item.get("role")
        if role == "star" and pe_pct is not None and pe_pct > 0.6:
            star_expensive = True
        cheap = False
        if pe_pct is not None and pe_pct <= thresholds["pe_percentile_cheap"]:
            cheap = True
        if erp is not None and erp >= thresholds["erp_proxy_thick"]:
            cheap = True
        if role in {"broad", "growth"} and cheap:
            cheap_hits += 1

    if cheap_hits >= 1:
        score = 1.0
        reason = "沪深300或创业板估值分位/股债差达到偏便宜阈值"
        if star_expensive:
            reason += "；科创50仍偏贵，跌得多≠便宜"
    elif valuations:
        score = 0.0
        reason = "主要宽基估值未达便宜阈值"
        if star_expensive:
            reason += "；科创50估值仍高"
    else:
        score = 0.0
        reason = "估值证据不足"

    return {
        "id": 4,
        "name": "估值便宜吗",
        "score": score,
        "max_score": 1.0,
        "status": "ok",
        "reason": reason,
        "evidence": evidence,
        "missing": [],
        "note": "股债收益差为蛋卷PE与bond_yield代理，不是中金ERP口径",
    }


def _score_external(
    market_items: Dict[str, Dict[str, Any]],
    macro_items: Dict[str, Dict[str, Any]],
    gold_signals: Dict[str, Any],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    evidence: List[str] = []
    worsening = 0
    easing = 0
    missing: List[str] = []

    vix = market_items.get("^VIX")
    if vix:
        change_5d = vix.get("change_5d_pct")
        evidence.append(
            f"VIX={_fmt(vix.get('price'))} 5日{_fmt(change_5d)}%"
            f"（{vix.get('price_date') or '未知'}）"
        )
        if (vix.get("price") or 0) >= thresholds["vix_elevated"] and (
            change_5d is None or change_5d >= 0
        ):
            worsening += 1
        elif change_5d is not None and change_5d < 0:
            easing += 1
    else:
        missing.append("VIX")

    for symbol, name in (("005930.KS", "三星电子"), ("000660.KS", "SK海力士")):
        item = market_items.get(symbol)
        if not item:
            missing.append(name)
            continue
        change_5d = item.get("change_5d_pct")
        evidence.append(
            f"{name}5日{_fmt(change_5d)}%（{item.get('price_date') or '未知'}）"
        )
        if change_5d is not None and change_5d <= thresholds["storage_5d_weak_pct"]:
            worsening += 1
        elif change_5d is not None and change_5d > 0:
            easing += 1

    for symbol, name, field in (
        ("^TNX", "美债10Y", "change_20d_pts"),
        ("ZQ=F", "联邦基金期货隐含利率", "change_20d_pts"),
        ("DFII10", "实际利率", "change_20d_pts"),
    ):
        item = macro_items.get(symbol)
        if not item or item.get(field) is None:
            continue
        change = item.get(field)
        evidence.append(f"{name}20日{change:+.2f}pt")
        if change >= thresholds["rate_20d_hawkish_pts"]:
            worsening += 1
        elif change <= -thresholds["rate_20d_hawkish_pts"]:
            easing += 1

    gold_level = (gold_signals or {}).get("level")
    if gold_level:
        evidence.append(f"黄金脆弱性等级={gold_level}")
        if gold_level in {"中", "高"}:
            worsening += 1
        elif gold_level == "低":
            easing += 1

    if worsening > 0 and easing == 0:
        score, reason = 0.0, "外生冲击指标仍在恶化或高位未缓和"
    elif easing > worsening and worsening == 0:
        score, reason = 1.0, "外生冲击主要指标已缓和"
    elif easing > 0 or worsening > 0:
        score, reason = 0.5, "外生冲击部分缓和但仍有压力"
    else:
        score, reason = 0.0, "外生冲击关键指标数据不足，暂不给分"

    return {
        "id": 5,
        "name": "外冲结束了吗",
        "score": score,
        "max_score": 1.0,
        "status": "ok" if evidence else "missing",
        "reason": reason,
        "evidence": evidence,
        "missing": missing,
        "note": "外冲结束通常不由A股单边决定，需盯利率、存储链与VIX",
    }


def _interpret_total(total: float) -> Dict[str, str]:
    if total >= 4:
        return {
            "label": "赔率明显改善",
            "action_bias": "可开始研究并分批建仓（非确认底部）",
            "summary": "多项条件改善，适合研究清单与小步分批，而非一次性满仓。",
        }
    if total >= 2.5:
        return {
            "label": "赔率改善但不确定",
            "action_bias": "可小仓分批，必须写清失效条件",
            "summary": "赔率较前改善，但外冲或盈利等关键条件仍未闭合。",
        }
    return {
        "label": "观察/防守为主",
        "action_bias": "以观察与防守为主，避免追跌式重仓",
        "summary": "可核验条件不足或仍偏弱，优先风控与观察清单。",
    }


def _candidate_universe(
    market_items: Dict[str, Dict[str, Any]],
    valuations: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """仅输出本轮已有行情的配置标的，供报告配置表引用。"""
    preferred = [
        ("000300", "沪深300", "broad"),
        ("512800.SS", "银行ETF", "finance"),
        ("159928.SZ", "消费ETF", "consumer"),
        ("399006", "创业板指", "growth"),
        ("512480.SS", "半导体ETF", "tech"),
        ("000688", "科创50", "star"),
    ]
    candidates: List[Dict[str, Any]] = []
    for symbol, name, role in preferred:
        item = market_items.get(symbol)
        if not item:
            continue
        valuation = valuations.get(symbol) or {}
        note = ""
        if role == "star" and (valuation.get("pe_percentile") or 0) > 0.6:
            note = "估值仍偏高，跌得多≠便宜"
        elif role == "growth" and (valuation.get("pe_percentile") or 1) <= 0.4:
            note = "估值分位已偏低，可作成长宽基候选"
        elif role == "broad":
            note = "宽基分批候选，优先于个股抄底"
        elif role == "finance":
            note = "红利/金融防御分批候选"
        candidates.append(
            {
                "symbol": symbol,
                "name": item.get("name") or name,
                "role": role,
                "price": item.get("price"),
                "price_date": item.get("price_date"),
                "change_5d_pct": item.get("change_5d_pct"),
                "drawdown_from_high_252d_pct": item.get(
                    "drawdown_from_high_252d_pct"
                ),
                "pe": valuation.get("pe"),
                "pe_percentile": valuation.get("pe_percentile"),
                "note": note,
            }
        )
    return candidates


def _fmt(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) <= 1.5:
        return f"{number * 100:.1f}%"
    return f"{number:.2f}%"
