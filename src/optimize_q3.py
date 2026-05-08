# -*- coding: utf-8 -*-
"""问题三：人工复核优先级与资源约束优化。"""
from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config
from src.utils import clip01, contains_any, ensure_dirs, get_logger, matched_keywords, resolve_data_path, save_excel_sheets, safe_str

YEAR_MONTH_RE = re.compile(r"(20\d{2})[-年/.](0?[1-9]|1[0-2])")
QUARTER_RE = re.compile(r"(20\d{2})\s*(?:Q|第?)([1-4一二三四])")


def _as_bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    text = safe_str(x).strip().lower()
    return text in {"true", "1", "yes", "y", "是", "需要", "明确", "t"}


def _reference_date() -> datetime:
    try:
        return datetime.strptime(config.REFERENCE_DATE, "%Y-%m-%d")
    except Exception:
        return datetime.now()


def _parse_time_recency_score(text: str) -> float:
    """从时间信息中估计时效性，近 6 个月或未来 3 个月给较高分。"""
    text = safe_str(text)
    ref = _reference_date()
    dates: List[datetime] = []
    for y, m in YEAR_MONTH_RE.findall(text):
        try:
            dates.append(datetime(int(y), int(m), 1))
        except Exception:
            pass
    qmap = {"1": 1, "2": 4, "3": 7, "4": 10, "一": 1, "二": 4, "三": 7, "四": 10}
    for y, q in QUARTER_RE.findall(text):
        try:
            dates.append(datetime(int(y), qmap.get(q, 1), 1))
        except Exception:
            pass
    if not dates:
        return 0.0
    # 取距离参考日期最近的一条时间信息。
    nearest = min(dates, key=lambda d: abs((ref - d).days))
    delta = (ref - nearest).days
    if -90 <= delta <= 60:
        return 0.35
    if 60 < delta <= 180:
        return 0.25
    if 180 < delta <= 365:
        return 0.15
    if delta < -90:
        return 0.20
    return 0.08


def _text_for_priority(row: pd.Series) -> str:
    fields = [
        row.get("title_guess", ""),
        row.get("summary", ""),
        row.get("document_keywords", ""),
        row.get("business_keywords", ""),
        row.get("business_keyword_categories", ""),
        row.get("classification_basis", ""),
        row.get("time_info", ""),
    ]
    return " ".join(safe_str(x) for x in fields)


def _urgency_score(row: pd.Series) -> Tuple[float, List[str]]:
    text = _text_for_priority(row)
    reasons: List[str] = []
    score = 0.10
    time_text = safe_str(row.get("time_info", "")) + " " + safe_str(row.get("summary", ""))
    recency = _parse_time_recency_score(time_text)
    if recency > 0:
        score += recency
        reasons.append("含时间信息且具备时效性")
    kw = matched_keywords(text, config.URGENCY_KEYWORDS, max_items=8)
    if kw:
        add = min(0.40, 0.08 * len(kw))
        score += add
        reasons.append(f"命中时效关键词：{'、'.join(kw)}")
    if _as_bool(row.get("has_date", False)):
        score += 0.10
        reasons.append("含日期")
    if any(w in text for w in ["截止", "申报", "报送", "公示", "会议"]):
        score += 0.15
        reasons.append("涉及截止/申报/公示/会议类流程")
    return round(clip01(score), 6), reasons


def _misclassification_risk_score(row: pd.Series) -> Tuple[float, List[str]]:
    top1 = clip01(row.get("top1_similarity", 0))
    margin = max(0.0, float(row.get("margin", 0) or 0))
    conf = clip01(row.get("classification_confidence", 0))
    margin_score = clip01(margin / max(config.CLEAR_MARGIN_THRESHOLD * 2, 1e-6))
    status = safe_str(row.get("classification_status", ""))
    risk = 0.45 * (1 - conf) + 0.25 * (1 - top1) + 0.20 * (1 - margin_score)
    reasons: List[str] = []
    if status in {"无法明确归类", "多类别特征", "中等置信归类"}:
        risk += 0.10
        reasons.append(f"归类状态={status}")
    if _as_bool(row.get("need_ocr", False)) or safe_str(row.get("read_status", "")) in {"read_failed", "need_ocr", "unsupported", "empty_text"}:
        risk += 0.12
        reasons.append("文本抽取/OCR状态异常")
    if margin < config.CLEAR_MARGIN_THRESHOLD:
        reasons.append("Top1/Top2 差距小")
    if top1 < config.UNABLE_TOP1_SIM_THRESHOLD:
        reasons.append("Top1 相似度低")
    return round(clip01(risk), 6), reasons


def _review_necessity_score(row: pd.Series, urgency: float, risk: float) -> Tuple[float, List[str]]:
    text = _text_for_priority(row)
    score = 0.10
    reasons: List[str] = []
    if _as_bool(row.get("need_manual_review", False)):
        score += 0.25
        reasons.append("问题二已标记需人工复核")
    status = safe_str(row.get("classification_status", ""))
    if status == "无法明确归类":
        score += 0.30
        reasons.append("主题归属不明确")
    elif status == "多类别特征":
        score += 0.22
        reasons.append("同时具有多类别特征")
    elif status == "中等置信归类":
        score += 0.15
        reasons.append("中等置信归类")

    fund_kw = matched_keywords(text, config.FUND_KEYWORDS, max_items=10)
    has_amount = _as_bool(row.get("has_amount", False))
    if fund_kw or has_amount:
        score += 0.25
        reasons.append("涉及资金分配/金额：" + "、".join(fund_kw[:6]))
    high_risk_kw = matched_keywords(text, config.HIGH_RISK_KEYWORDS, max_items=10)
    if high_risk_kw:
        score += 0.12
        reasons.append("命中高风险业务关键词：" + "、".join(high_risk_kw[:6]))
    if urgency >= 0.70:
        score += 0.14
        reasons.append("时效要求较高")
    if risk >= 0.70:
        score += 0.14
        reasons.append("错分风险较高")
    if _as_bool(row.get("need_ocr", False)) or safe_str(row.get("read_status", "")) in {"read_failed", "need_ocr", "unsupported", "empty_text"}:
        score += 0.16
        reasons.append("抽取失败或需OCR")
    return round(clip01(score), 6), reasons


def _estimated_review_time(row: pd.Series, urgency: float, risk: float, necessity: float) -> float:
    ext = safe_str(row.get("file_ext", "")).lower()
    base = config.REVIEW_MINUTES_BY_EXT.get(ext, config.BASE_REVIEW_MINUTES)
    try:
        text_len = float(row.get("text_length", 0) or 0)
    except Exception:
        text_len = 0
    length_add = min(12.0, math.log1p(max(text_len, 0)) / math.log(50000) * 10.0) if text_len > 0 else 3.0
    add = length_add
    if _as_bool(row.get("has_amount", False)):
        add += 3.0
    if safe_str(row.get("classification_status", "")) in {"无法明确归类", "多类别特征"}:
        add += 4.0
    if safe_str(row.get("read_status", "")) in {"read_failed", "need_ocr", "unsupported"}:
        add += 5.0
    if risk >= 0.75 or necessity >= 0.75:
        add += 3.0
    minutes = min(config.MAX_REVIEW_MINUTES, base + add)
    return round(float(minutes), 2)


def _priority_level(score: float) -> str:
    if score >= config.PRIORITY_LEVEL_THRESHOLDS["high"]:
        return "高"
    if score >= config.PRIORITY_LEVEL_THRESHOLDS["medium"]:
        return "中"
    return "低"


def compute_priority(q2_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    w = config.PRIORITY_WEIGHTS
    for _, row in q2_df.iterrows():
        urgency, urgency_reasons = _urgency_score(row)
        risk, risk_reasons = _misclassification_risk_score(row)
        necessity, necessity_reasons = _review_necessity_score(row, urgency, risk)
        priority = round(w["urgency"] * urgency + w["misclassification_risk"] * risk + w["review_necessity"] * necessity, 6)
        minutes = _estimated_review_time(row, urgency, risk, necessity)
        cost = round(minutes / 60 * config.REVIEW_HOURLY_COST, 2)
        text = _text_for_priority(row)
        fund_related = bool(matched_keywords(text, config.FUND_KEYWORDS, max_items=1)) or _as_bool(row.get("has_amount", False))
        need_review = (
            _as_bool(row.get("need_manual_review", False))
            or priority >= config.NEED_REVIEW_PRIORITY_THRESHOLD
            or (fund_related and safe_str(row.get("classification_status", "")) != "明确归类")
            or urgency >= 0.82
        )
        reasons = urgency_reasons + risk_reasons + necessity_reasons
        if not reasons:
            reasons = ["自动归类较稳定，默认低优先级"]
        out = row.to_dict()
        out.update(
            {
                "urgency_score": urgency,
                "misclassification_risk_score": risk,
                "review_necessity_score": necessity,
                "priority_score": priority,
                "priority_level": _priority_level(priority),
                "estimated_review_time": minutes,
                "estimated_review_cost": cost,
                "need_manual_review_q3": bool(need_review),
                "review_reason": "；".join(dict.fromkeys([r for r in reasons if r])),
                "fund_related": bool(fund_related),
            }
        )
        rows.append(out)
    df = pd.DataFrame(rows)
    return df.sort_values(["priority_score", "misclassification_risk_score", "urgency_score"], ascending=False).reset_index(drop=True)


def _detect_col(cols: List[str], candidates: List[str]) -> str:
    for cand in candidates:
        for col in cols:
            if cand in str(col):
                return col
    raise KeyError(f"无法在列 {cols} 中找到 {candidates}")


def _load_scenarios(mode: str = "sample") -> pd.DataFrame:
    if mode == "full":
        p = Path(config.DATASET4_XLSX)
        if not p.exists():
            p = resolve_data_path(config.DATASET4_SAMPLE_XLSX, must_exist=False)
    else:
        p = resolve_data_path(config.DATASET4_SAMPLE_XLSX, must_exist=False)
        if not p.exists():
            p = resolve_data_path(config.DATASET4_XLSX, must_exist=False)
    if not p.exists():
        raise FileNotFoundError(f"找不到数据集4：{p}")
    df = pd.read_excel(p, sheet_name=0)
    cols = list(df.columns)
    scenario_col = _detect_col(cols, ["场景", "编号"])
    hours_col = _detect_col(cols, ["人工工时", "工时"])
    auto_col = _detect_col(cols, ["自动归档", "自动"])
    manual_col = _detect_col(cols, ["人工复核能力", "复核能力", "人工复核"])
    out = df[[scenario_col, hours_col, auto_col, manual_col]].copy()
    out.columns = ["scenario_id", "daily_manual_hours", "auto_archive_capacity", "manual_review_capacity"]
    out["daily_manual_hours"] = pd.to_numeric(out["daily_manual_hours"], errors="coerce").fillna(0)
    out["auto_archive_capacity"] = pd.to_numeric(out["auto_archive_capacity"], errors="coerce").fillna(0).astype(int)
    out["manual_review_capacity"] = pd.to_numeric(out["manual_review_capacity"], errors="coerce").fillna(0).astype(int)
    return out


def _select_for_scenario(priority_df: pd.DataFrame, scenario: pd.Series) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    candidates = priority_df[priority_df["need_manual_review_q3"].astype(bool)].copy()
    # 高优先级优先；相同优先级下优先单位时间收益更高者。
    candidates["priority_per_minute"] = candidates["priority_score"] / candidates["estimated_review_time"].replace(0, np.nan)
    candidates["priority_per_minute"] = candidates["priority_per_minute"].fillna(0)
    candidates = candidates.sort_values(["priority_score", "priority_per_minute", "misclassification_risk_score"], ascending=False)

    max_hours = float(scenario["daily_manual_hours"])
    max_minutes = max_hours * 60
    max_count = int(scenario["manual_review_capacity"])
    selected_rows: List[pd.Series] = []
    used_minutes = 0.0
    for _, row in candidates.iterrows():
        t = float(row.get("estimated_review_time", 0) or 0)
        if len(selected_rows) + 1 > max_count:
            continue
        if used_minutes + t > max_minutes:
            continue
        selected_rows.append(row)
        used_minutes += t

    selected = pd.DataFrame(selected_rows)
    if len(selected) > 0:
        selected = selected.reset_index(drop=True)
        selected["scenario_rank"] = np.arange(1, len(selected) + 1)
        selected["scenario_id"] = scenario["scenario_id"]
    total_docs = len(priority_df)
    auto_count = total_docs - len(selected)
    summary = {
        "scenario_id": scenario["scenario_id"],
        "daily_manual_hours": max_hours,
        "manual_review_capacity": max_count,
        "auto_archive_capacity": int(scenario["auto_archive_capacity"]),
        "candidate_need_review_count": int(len(candidates)),
        "selected_review_count": int(len(selected)),
        "not_selected_review_candidate_count": int(max(0, len(candidates) - len(selected))),
        "hours_used": round(used_minutes / 60, 4),
        "hours_utilization": round(used_minutes / max(max_minutes, 1), 6),
        "selected_priority_score_sum": round(float(selected["priority_score"].sum()) if len(selected) else 0.0, 6),
        "selected_avg_priority_score": round(float(selected["priority_score"].mean()) if len(selected) else 0.0, 6),
        "estimated_review_cost_sum": round(float(selected["estimated_review_cost"].sum()) if len(selected) else 0.0, 2),
        "auto_archive_count": int(auto_count),
        "auto_archive_exceeds_capacity": bool(auto_count > int(scenario["auto_archive_capacity"])),
        "auto_archive_backlog": int(max(0, auto_count - int(scenario["auto_archive_capacity"]))),
    }
    return selected, summary


def run_q3_optimization(q2_df: pd.DataFrame | None = None, mode: str = "sample") -> Tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs()
    logger = get_logger("optimize_q3")
    if q2_df is None:
        if not Path(config.Q2_CLASSIFICATION_XLSX).exists():
            raise FileNotFoundError("找不到 outputs/q2_new_data_classification.xlsx，请先运行 q2。")
        q2_df = pd.read_excel(config.Q2_CLASSIFICATION_XLSX, sheet_name="new_data_classification")

    priority_df = compute_priority(q2_df)
    scenarios = _load_scenarios(mode)
    selected_sheets: Dict[str, pd.DataFrame] = {}
    summary_rows: List[Dict[str, Any]] = []

    membership = priority_df[["file_id", "dataset_name", "file_name", "priority_score", "priority_level", "need_manual_review_q3"]].copy()
    for _, scenario in scenarios.iterrows():
        selected, summary = _select_for_scenario(priority_df, scenario)
        sid = safe_str(scenario["scenario_id"])
        summary_rows.append(summary)
        selected_sheets[f"selected_{sid}"] = selected
        membership[f"selected_{sid}"] = membership["file_id"].isin(selected.get("file_id", pd.Series(dtype=str))).astype(bool) if len(selected) else False
        rank_map = dict(zip(selected.get("file_id", []), selected.get("scenario_rank", []))) if len(selected) else {}
        membership[f"rank_{sid}"] = membership["file_id"].map(rank_map).fillna("")

    scenario_summary = pd.DataFrame(summary_rows)
    # 将场景选择标记合并到优先级总表。
    priority_with_membership = priority_df.merge(membership.drop(columns=["dataset_name", "file_name", "priority_score", "priority_level", "need_manual_review_q3"], errors="ignore"), on="file_id", how="left")

    save_excel_sheets({"review_priority": priority_with_membership}, config.Q3_REVIEW_PRIORITY_XLSX)
    sheets = {"scenario_summary": scenario_summary, "scenario_membership": membership}
    for name, df in selected_sheets.items():
        sheets[name[:31]] = df
    save_excel_sheets(sheets, config.Q3_SCENARIO_COMPARISON_XLSX)
    logger.info("问题三完成：%s, %s", config.Q3_REVIEW_PRIORITY_XLSX, config.Q3_SCENARIO_COMPARISON_XLSX)
    return priority_with_membership, scenario_summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="计算复核优先级并进行资源约束优化")
    parser.add_argument("--mode", default=config.RUN_MODE_DEFAULT, choices=["sample", "full"])
    args = parser.parse_args()
    run_q3_optimization(mode=args.mode)
