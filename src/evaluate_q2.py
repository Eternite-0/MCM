# -*- coding: utf-8 -*-
"""问题二：分类合理性、可解释性和迁移适用性评价。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import config
from src.utils import clip01, ensure_dirs, filter_informative_keywords, get_logger, parse_keywords, save_excel_sheets, safe_str


def _dataset_display_name(dataset_name: Any) -> str:
    mapping = {
        "dataset2_new_files": "数据集2：后续流入的半结构化记录数据",
        "dataset3_new_records": "数据集3：后续流入的匿名原始文件数据",
    }
    return mapping.get(safe_str(dataset_name), safe_str(dataset_name))


def _load_q2(q2_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if q2_df is not None:
        return q2_df.copy()
    if not Path(config.Q2_CLASSIFICATION_XLSX).exists():
        raise FileNotFoundError("找不到 outputs/q2_new_data_classification.xlsx，请先运行 q2。")
    return pd.read_excel(config.Q2_CLASSIFICATION_XLSX, sheet_name="new_data_classification")


def _group_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    n = len(df)
    if n == 0:
        return {
            "n_documents": 0,
            "clear_rate": 0.0,
            "multi_category_rate": 0.0,
            "unable_rate": 0.0,
            "manual_review_rate": 0.0,
            "mean_top1_similarity": 0.0,
            "mean_margin": 0.0,
            "mean_confidence": 0.0,
            "explain_keyword_nonempty_rate": 0.0,
            "explain_keyword_informative_rate": 0.0,
            "business_keyword_rate": 0.0,
            "document_keyword_informative_rate": 0.0,
            "rationality_score": 0.0,
            "explainability_score": 0.0,
            "transfer_applicability_score": 0.0,
            "comprehensive_score": 0.0,
        }
    top1 = pd.to_numeric(df.get("top1_similarity", 0), errors="coerce").fillna(0)
    margin = pd.to_numeric(df.get("margin", 0), errors="coerce").fillna(0)
    conf = pd.to_numeric(df.get("classification_confidence", 0), errors="coerce").fillna(0)
    clear_rate = df.get("is_clear_classification", False).astype(bool).mean()
    multi_rate = df.get("has_multi_category_feature", False).astype(bool).mean()
    unable_rate = df.get("is_unable_to_classify", False).astype(bool).mean()
    review_rate = df.get("need_manual_review", False).astype(bool).mean()
    explain_keywords = df.get("explainable_keywords", "").fillna("").astype(str)
    document_keywords = df.get("document_keywords", "").fillna("").astype(str)
    explain_rate = explain_keywords.map(lambda x: len(parse_keywords(x)) > 0).mean()
    explain_informative_rate = explain_keywords.map(lambda x: len(filter_informative_keywords(parse_keywords(x))) > 0).mean()
    doc_keyword_quality = document_keywords.map(
        lambda x: len(filter_informative_keywords(parse_keywords(x))) / max(len(parse_keywords(x)), 1)
    ).mean()
    doc_keyword_richness = document_keywords.map(lambda x: len(filter_informative_keywords(parse_keywords(x)))).mean()
    business_rate = df.get("has_business_keyword", False).astype(bool).mean() if "has_business_keyword" in df.columns else 0.0
    mean_top1 = float(top1.mean())
    mean_margin = float(margin.mean())
    mean_conf = float(conf.mean())
    margin_score = float(np.clip(mean_margin / max(config.CLEAR_MARGIN_THRESHOLD * 2, 1e-6), 0, 1))

    rationality = clip01(0.40 * mean_top1 + 0.25 * margin_score + 0.20 * clear_rate + 0.15 * (1 - unable_rate))
    explainability = clip01(
        0.40 * explain_informative_rate
        + 0.25 * business_rate
        + 0.20 * min(doc_keyword_richness / 8, 1)
        + 0.15 * doc_keyword_quality
    )
    transfer = clip01(0.45 * mean_top1 + 0.25 * mean_conf + 0.15 * (1 - unable_rate) + 0.15 * (1 - review_rate))
    comprehensive = clip01(0.40 * rationality + 0.30 * explainability + 0.30 * transfer)
    return {
        "n_documents": int(n),
        "clear_rate": round(float(clear_rate), 6),
        "multi_category_rate": round(float(multi_rate), 6),
        "unable_rate": round(float(unable_rate), 6),
        "manual_review_rate": round(float(review_rate), 6),
        "mean_top1_similarity": round(mean_top1, 6),
        "mean_margin": round(mean_margin, 6),
        "mean_confidence": round(mean_conf, 6),
        "explain_keyword_nonempty_rate": round(float(explain_rate), 6),
        "explain_keyword_informative_rate": round(float(explain_informative_rate), 6),
        "business_keyword_rate": round(float(business_rate), 6),
        "document_keyword_informative_rate": round(float(doc_keyword_quality), 6),
        "rationality_score": round(float(rationality), 6),
        "explainability_score": round(float(explainability), 6),
        "transfer_applicability_score": round(float(transfer), 6),
        "comprehensive_score": round(float(comprehensive), 6),
    }


def _metric_description() -> Dict[str, str]:
    return {
        "n_documents": "参与问题二归类的新流入文件/记录数量。",
        "clear_rate": f"满足 top1_similarity >= {config.CLEAR_TOP1_SIM_THRESHOLD:.2f} 且 margin >= {config.CLEAR_MARGIN_THRESHOLD:.2f} 的明确归类比例。",
        "multi_category_rate": "Top1 足够但 Top1/Top2 差距小，具有多类别特征的比例。",
        "unable_rate": f"top1_similarity < {config.UNABLE_TOP1_SIM_THRESHOLD:.2f}，无法明确归类的比例。",
        "manual_review_rate": "按归类阈值、文本抽取状态和置信度判断需要人工复核的比例。",
        "mean_top1_similarity": "新文件与最相似历史类别的平均融合得分；融合中心相似度、历史近邻相似度和关键词证据。",
        "mean_margin": "Top1 与 Top2 类别融合得分差值的平均值，越大说明类别边界越清晰。",
        "mean_confidence": "由 top1 相似度和 margin 综合得到的平均归类置信度。",
        "explain_keyword_nonempty_rate": "可解释关键词非空的比例。",
        "explain_keyword_informative_rate": "剔除图像文本噪声、截断标记和 URL/文件格式片段后，可解释关键词仍非空的比例。",
        "business_keyword_rate": "命中业务关键词的比例，用于反映业务语义覆盖。",
        "document_keyword_informative_rate": "文档关键词中保留为信息性关键词的平均比例，用于反映关键词质量。",
        "rationality_score": "综合 Top1 融合得分、margin、明确归类率和无法归类率构造的合理性得分。",
        "explainability_score": "综合信息性可解释关键词、业务关键词、关键词丰富度和关键词质量构造的可解释性得分。",
        "transfer_applicability_score": "综合新数据融合得分、置信度和复核压力构造的迁移适用性得分。",
        "comprehensive_score": "合理性、可解释性和迁移适用性的综合量化评价。",
    }


def run_q2_evaluation(q2_df: pd.DataFrame | None = None) -> pd.DataFrame:
    ensure_dirs()
    logger = get_logger("evaluate_q2")
    df = _load_q2(q2_df)
    overall = _group_metrics(df)
    desc = _metric_description()
    overall_df = pd.DataFrame(
        [{"metric": k, "value": v, "description": desc.get(k, "")} for k, v in overall.items()]
    )

    by_dataset_rows: List[Dict[str, Any]] = []
    for dataset, sub in df.groupby("dataset_name", dropna=False):
        m = _group_metrics(sub)
        by_dataset_rows.append({"dataset_name": dataset, "dataset_display_name": _dataset_display_name(dataset), **m})
    by_dataset = pd.DataFrame(by_dataset_rows)

    by_cat_rows: List[Dict[str, Any]] = []
    if "top1_category_name" in df.columns:
        for cat, sub in df.groupby("top1_category_name", dropna=False):
            m = _group_metrics(sub)
            by_cat_rows.append({"top1_category_name": cat, "top1_category_id": safe_str(sub.get("top1_category_id", pd.Series([""])).iloc[0]), **m})
    by_category = pd.DataFrame(by_cat_rows)

    status_dist = (
        df.get("classification_status", pd.Series(dtype=str))
        .fillna("")
        .astype(str)
        .value_counts()
        .rename_axis("classification_status")
        .reset_index(name="count")
    )
    if len(df):
        status_dist["rate"] = status_dist["count"] / len(df)

    threshold_rules = pd.DataFrame(
        [
            {
                "rule_name": "明确归类",
                "condition": f"top1_similarity >= {config.CLEAR_TOP1_SIM_THRESHOLD:.2f} 且 margin >= {config.CLEAR_MARGIN_THRESHOLD:.2f}",
                "action": "自动归入 Top1 类别，通常无需人工复核",
            },
            {
                "rule_name": "多类别特征",
                "condition": f"top1_similarity >= {config.MULTI_TOP1_SIM_THRESHOLD:.2f} 且 margin < {config.MULTI_MARGIN_THRESHOLD:.2f}",
                "action": "保留 Top1/Top2 候选，进入人工复核或多标签讨论",
            },
            {
                "rule_name": "无法明确归类",
                "condition": f"top1_similarity < {config.UNABLE_TOP1_SIM_THRESHOLD:.2f}",
                "action": "标记无法明确归类，需要人工复核或作为新主题候选",
            },
            {
                "rule_name": "中等置信归类",
                "condition": f"{config.UNABLE_TOP1_SIM_THRESHOLD:.2f} <= top1_similarity < {config.CLEAR_TOP1_SIM_THRESHOLD:.2f}，或未同时满足明确/多类别规则",
                "action": "可暂存 Top1 候选，但建议纳入低优先级复核池",
            },
        ]
    )

    save_excel_sheets(
        {
            "overall_metrics": overall_df,
            "by_dataset": by_dataset,
            "by_top1_category": by_category,
            "status_distribution": status_dist,
            "threshold_rules": threshold_rules,
        },
        config.Q2_EVALUATION_XLSX,
    )
    logger.info("问题二评价完成：%s；综合得分=%.4f", config.Q2_EVALUATION_XLSX, overall.get("comprehensive_score", 0.0))
    return overall_df


if __name__ == "__main__":
    run_q2_evaluation()
