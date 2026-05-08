# -*- coding: utf-8 -*-
"""问题二：新流入数据归类。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

import config
from src.utils import (
    clip01,
    cosine_similarity_matrix,
    ensure_dirs,
    filter_informative_keywords,
    get_logger,
    load_json,
    parse_keywords,
    save_excel_sheets,
    safe_str,
)


def _load_inputs(features_df: pd.DataFrame | None = None, vectors: np.ndarray | None = None) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    if features_df is None:
        if not Path(config.FEATURES_CSV).exists():
            raise FileNotFoundError("找不到 outputs/features.csv，请先运行 feature_engineering。")
        features_df = pd.read_csv(config.FEATURES_CSV, encoding="utf-8-sig")
    if vectors is None:
        if not Path(config.DOCUMENT_VECTORS_NPY).exists():
            raise FileNotFoundError("找不到 outputs/document_vectors.npy，请先运行 feature_engineering。")
        vectors = np.load(config.DOCUMENT_VECTORS_NPY)
    if not Path(config.Q1_CATEGORY_CENTERS_PATH).exists() or not Path(config.Q1_CATEGORY_META_PATH).exists():
        raise FileNotFoundError("找不到问题一模型缓存，请先运行 q1。")
    centers = np.load(config.Q1_CATEGORY_CENTERS_PATH)
    meta = load_json(config.Q1_CATEGORY_META_PATH, default={}) or {}
    categories = sorted(meta.get("categories", []), key=lambda x: int(x.get("category_label", 0)))
    if len(categories) != centers.shape[0]:
        raise ValueError("类别元数据数量与中心向量数量不一致，请重新运行 q1。")
    return features_df, vectors, centers, categories


def _as_bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    text = safe_str(x).strip().lower()
    return text in {"true", "1", "yes", "y", "是", "需要", "t"}


def _dataset_display_name(dataset_name: Any) -> str:
    mapping = {
        "dataset2_new_files": "数据集2：后续流入的半结构化记录数据",
        "dataset3_new_records": "数据集3：后续流入的匿名原始文件数据",
    }
    return mapping.get(safe_str(dataset_name), safe_str(dataset_name))


def _classification_status(top1_sim: float, margin: float) -> Tuple[str, bool, bool, bool]:
    if top1_sim >= config.CLEAR_TOP1_SIM_THRESHOLD and margin >= config.CLEAR_MARGIN_THRESHOLD:
        return "明确归类", True, False, False
    if top1_sim >= config.MULTI_TOP1_SIM_THRESHOLD and margin < config.MULTI_MARGIN_THRESHOLD:
        return "多类别特征", False, True, False
    if top1_sim < config.UNABLE_TOP1_SIM_THRESHOLD:
        return "无法明确归类", False, False, True
    return "中等置信归类", False, False, False


def _confidence(top1_sim: float, margin: float) -> float:
    top1_norm = clip01(top1_sim)
    margin_norm = clip01(margin / max(config.CLEAR_MARGIN_THRESHOLD * 2, 1e-6))
    return round(0.70 * top1_norm + 0.30 * margin_norm, 6)


def _explain_keywords(doc_keywords: str, category_keywords: List[str], topn: int = 12) -> str:
    doc_kws = filter_informative_keywords(parse_keywords(doc_keywords))
    cat_set = set(filter_informative_keywords(category_keywords))
    overlap = [kw for kw in doc_kws if kw in cat_set]
    if overlap:
        return "，".join(overlap[:topn])
    # 如果词面无交集，返回文档关键词中可解释性最强的前若干个。
    return "，".join(doc_kws[:topn])


def _load_history_exemplars(features_df: pd.DataFrame, categories: List[Dict[str, Any]]) -> Dict[int, np.ndarray]:
    """读取问题一输出，构建每个类别的历史近邻样本索引。

    问题二不使用监督标签训练分类器；这里仅使用问题一已经形成的历史聚类结果，
    作为类别中心之外的“代表文件证据”，避免单一中心抹平类内差异。
    """
    cat_id_to_label = {
        safe_str(cat.get("category_id", f"C{i + 1:02d}")): int(cat.get("category_label", i))
        for i, cat in enumerate(categories)
    }
    out: Dict[int, List[int]] = {int(cat.get("category_label", i)): [] for i, cat in enumerate(categories)}
    if not Path(config.Q1_CLASSIFICATION_XLSX).exists():
        return {k: np.asarray(v, dtype=int) for k, v in out.items()}
    q1_df = pd.read_excel(config.Q1_CLASSIFICATION_XLSX, sheet_name="dataset1_classification")
    file_to_cat = {
        safe_str(row.get("file_id", "")): safe_str(row.get("category_id", ""))
        for _, row in q1_df.iterrows()
        if safe_str(row.get("category_id", "")).startswith("C")
    }
    for global_idx, row in features_df.iterrows():
        if safe_str(row.get("dataset_name", "")) != "dataset1_history":
            continue
        cat_id = file_to_cat.get(safe_str(row.get("file_id", "")), "")
        if cat_id in cat_id_to_label:
            out.setdefault(cat_id_to_label[cat_id], []).append(int(global_idx))
    return {k: np.asarray(v, dtype=int) for k, v in out.items()}


def _neighbor_scores(
    new_vectors: np.ndarray,
    all_vectors: np.ndarray,
    exemplar_indices: Dict[int, np.ndarray],
    n_categories: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    topk = max(1, int(getattr(config, "Q2_KNN_TOPK", 5)))
    scores = np.zeros((new_vectors.shape[0], n_categories), dtype=float)
    best_sims = np.zeros((new_vectors.shape[0], n_categories), dtype=float)
    best_global_indices = np.full((new_vectors.shape[0], n_categories), -1, dtype=int)
    for label in range(n_categories):
        idxs = exemplar_indices.get(label, np.asarray([], dtype=int))
        if len(idxs) == 0:
            continue
        sims = cosine_similarity_matrix(new_vectors, all_vectors[idxs])
        k = min(topk, sims.shape[1])
        if k == 1:
            top_vals = np.max(sims, axis=1).reshape(-1, 1)
        else:
            top_vals = np.partition(sims, -k, axis=1)[:, -k:]
        scores[:, label] = np.mean(np.maximum(top_vals, 0), axis=1)
        best_local = np.argmax(sims, axis=1)
        best_sims[:, label] = sims[np.arange(sims.shape[0]), best_local]
        best_global_indices[:, label] = idxs[best_local]
    return scores, best_sims, best_global_indices


def _keyword_score(doc_keywords: str, business_keywords: str, category: Dict[str, Any]) -> float:
    doc_terms = filter_informative_keywords(parse_keywords(doc_keywords) + parse_keywords(business_keywords))
    cat_terms = filter_informative_keywords(category.get("top_keywords", []))
    if not doc_terms or not cat_terms:
        return 0.0
    matches = 0
    used: set[str] = set()
    for d in doc_terms:
        for c in cat_terms:
            if c in used:
                continue
            if d == c or (len(d) >= 2 and len(c) >= 2 and (d in c or c in d)):
                matches += 1
                used.add(c)
                break
    return round(clip01(matches / max(4, min(len(cat_terms), 8))), 6)


def _fuse_scores(center_row: np.ndarray, neighbor_row: np.ndarray, keyword_row: np.ndarray) -> np.ndarray:
    weights = getattr(config, "Q2_SCORE_WEIGHTS", {}) or {}
    wc = float(weights.get("center", 0.45))
    wn = float(weights.get("neighbor", 0.40))
    wk = float(weights.get("keyword", 0.15))
    total = max(wc + wn + wk, 1e-9)
    center_pos = np.clip(center_row, 0, 1)
    neighbor_pos = np.clip(neighbor_row, 0, 1)
    keyword_pos = np.clip(keyword_row, 0, 1)
    return (wc * center_pos + wn * neighbor_pos + wk * keyword_pos) / total


def run_q2_classification(features_df: pd.DataFrame | None = None, vectors: np.ndarray | None = None) -> pd.DataFrame:
    ensure_dirs()
    logger = get_logger("classify_q2")
    features_df, vectors, centers, categories = _load_inputs(features_df, vectors)
    centers = normalize(centers, norm="l2")
    vectors = normalize(vectors, norm="l2")

    mask = features_df["dataset_name"].astype(str).isin(["dataset2_new_files", "dataset3_new_records"])
    new_df = features_df[mask].copy()
    new_indices = np.where(mask.to_numpy())[0]
    if len(new_df) == 0:
        raise ValueError("没有找到数据集2或数据集3的新流入数据。")

    new_vectors = vectors[new_indices]
    center_sims = cosine_similarity_matrix(new_vectors, centers)
    exemplar_indices = _load_history_exemplars(features_df, categories)
    neighbor_sims, neighbor_best_sims, neighbor_best_indices = _neighbor_scores(new_vectors, vectors, exemplar_indices, len(categories))
    rows: List[Dict[str, Any]] = []
    for row_pos, (global_idx, (_, row)) in enumerate(zip(new_indices, new_df.iterrows())):
        keyword_row = np.asarray(
            [
                _keyword_score(safe_str(row.get("keywords", "")), safe_str(row.get("business_keywords", "")), cat)
                for cat in categories
            ],
            dtype=float,
        )
        sim_row = _fuse_scores(center_sims[row_pos], neighbor_sims[row_pos], keyword_row)
        order = np.argsort(-sim_row)
        top1_idx = int(order[0])
        top2_idx = int(order[1]) if len(order) > 1 else top1_idx
        top1_sim = float(sim_row[top1_idx])
        top2_sim = float(sim_row[top2_idx]) if top2_idx != top1_idx else 0.0
        margin = top1_sim - top2_sim
        status, is_clear, has_multi, unable = _classification_status(top1_sim, margin)
        conf = _confidence(top1_sim, margin)
        read_status = safe_str(row.get("read_status", ""))
        need_ocr = _as_bool(row.get("need_ocr", False))
        top1_cat = categories[top1_idx]
        top2_cat = categories[top2_idx] if top2_idx != top1_idx else {"category_id": "", "category_name": "", "top_keywords": []}
        explain = _explain_keywords(safe_str(row.get("keywords", "")), top1_cat.get("top_keywords", []))
        nearest_idx = int(neighbor_best_indices[row_pos, top1_idx])
        nearest_name = safe_str(features_df.loc[nearest_idx, "file_name"]) if nearest_idx >= 0 and nearest_idx in features_df.index else ""
        nearest_sim = float(neighbor_best_sims[row_pos, top1_idx]) if nearest_idx >= 0 else 0.0
        need_manual = (
            (not is_clear)
            or conf < config.LOW_CONFIDENCE_REVIEW_THRESHOLD
            or read_status in {"read_failed", "unsupported", "need_ocr", "empty_text"}
            or need_ocr
        )
        rows.append(
            {
                "file_id": row.get("file_id", ""),
                "dataset_name": row.get("dataset_name", ""),
                "dataset_display_name": _dataset_display_name(row.get("dataset_name", "")),
                "file_name": row.get("file_name", ""),
                "file_path": row.get("file_path", ""),
                "file_ext": row.get("file_ext", ""),
                "file_size": row.get("file_size", 0),
                "read_status": read_status,
                "need_ocr": need_ocr,
                "title_guess": row.get("title_guess", ""),
                "text_length": row.get("text_length", 0),
                "time_info": row.get("time_info", ""),
                "top1_category_id": top1_cat.get("category_id", f"C{top1_idx + 1:02d}"),
                "top1_category_name": top1_cat.get("category_name", ""),
                "top2_category_id": top2_cat.get("category_id", f"C{top2_idx + 1:02d}" if top2_idx != top1_idx else ""),
                "top2_category_name": top2_cat.get("category_name", ""),
                "top1_similarity": round(top1_sim, 6),
                "top2_similarity": round(top2_sim, 6),
                "margin": round(margin, 6),
                "center_similarity_top1": round(float(center_sims[row_pos, top1_idx]), 6),
                "neighbor_similarity_top1": round(float(neighbor_sims[row_pos, top1_idx]), 6),
                "keyword_score_top1": round(float(keyword_row[top1_idx]), 6),
                "nearest_history_file": nearest_name,
                "nearest_history_similarity": round(nearest_sim, 6),
                "classification_confidence": conf,
                "classification_status": status,
                "is_clear_classification": bool(is_clear),
                "has_multi_category_feature": bool(has_multi),
                "is_unable_to_classify": bool(unable),
                "need_manual_review": bool(need_manual),
                "explainable_keywords": explain,
                "document_keywords": row.get("keywords", ""),
                "business_keywords": row.get("business_keywords", ""),
                "has_date": _as_bool(row.get("has_date", False)),
                "has_amount": _as_bool(row.get("has_amount", False)),
                "has_url": _as_bool(row.get("has_url", False)),
                "has_business_keyword": _as_bool(row.get("has_business_keyword", False)),
                "business_keyword_categories": row.get("business_keyword_categories", ""),
                "summary": row.get("summary", ""),
                "structure_sheet_count": row.get("structure_sheet_count", 0),
                "structure_page_count": row.get("structure_page_count", 0),
                "structure_paragraph_count": row.get("structure_paragraph_count", 0),
                "structure_table_count": row.get("structure_table_count", 0),
                "structure_row_count": row.get("structure_row_count", 0),
                "structure_col_count": row.get("structure_col_count", 0),
                "structure_numeric_cell_ratio": row.get("structure_numeric_cell_ratio", 0),
                "structure_text_cell_ratio": row.get("structure_text_cell_ratio", 0),
                "structure_source": row.get("structure_source", ""),
                "classification_basis": (
                    f"融合Top1={top1_cat.get('category_name','')}({top1_sim:.4f})；"
                    f"融合Top2={top2_cat.get('category_name','')}({top2_sim:.4f})；"
                    f"margin={margin:.4f}；中心相似度={center_sims[row_pos, top1_idx]:.4f}；"
                    f"近邻证据={neighbor_sims[row_pos, top1_idx]:.4f}；关键词证据={keyword_row[top1_idx]:.4f}；"
                    f"最近历史文件={nearest_name}({nearest_sim:.4f})；可解释关键词={explain}"
                ),
            }
        )

    out = pd.DataFrame(rows)
    save_excel_sheets({"new_data_classification": out}, config.Q2_CLASSIFICATION_XLSX)
    logger.info("问题二归类完成：%s；状态统计：%s", config.Q2_CLASSIFICATION_XLSX, out["classification_status"].value_counts().to_dict())
    return out


if __name__ == "__main__":
    run_q2_classification()
