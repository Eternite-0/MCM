# -*- coding: utf-8 -*-
"""问题一：历史文件无监督分类与主题归纳。"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

import config
from src.utils import (
    clip01,
    cosine_similarity_matrix,
    ensure_dirs,
    filter_informative_keywords,
    get_logger,
    parse_keywords,
    save_excel_sheets,
    save_json,
    safe_str,
)


def _load_features_vectors(features_df: pd.DataFrame | None = None, vectors: np.ndarray | None = None) -> Tuple[pd.DataFrame, np.ndarray]:
    if features_df is None:
        if not Path(config.FEATURES_CSV).exists():
            raise FileNotFoundError("找不到 outputs/features.csv，请先运行 feature_engineering。")
        features_df = pd.read_csv(config.FEATURES_CSV, encoding="utf-8-sig")
    if vectors is None:
        if not Path(config.DOCUMENT_VECTORS_NPY).exists():
            raise FileNotFoundError("找不到 outputs/document_vectors.npy，请先运行 feature_engineering。")
        vectors = np.load(config.DOCUMENT_VECTORS_NPY)
    if len(features_df) != vectors.shape[0]:
        raise ValueError(f"features 行数 {len(features_df)} 与向量行数 {vectors.shape[0]} 不一致。")
    return features_df, vectors


def _valid_dataset1_mask(df: pd.DataFrame, vectors: np.ndarray) -> np.ndarray:
    dataset_mask = df["dataset_name"].astype(str).eq("dataset1_history").to_numpy()
    text_len = pd.to_numeric(df.get("text_length", 0), errors="coerce").fillna(0).to_numpy()
    status = df.get("read_status", "").astype(str)
    status_mask = ~status.isin(["read_failed", "unsupported", "need_ocr"]).to_numpy()
    norm = np.linalg.norm(vectors, axis=1)
    return dataset_mask & status_mask & (text_len >= config.MIN_TEXT_LENGTH_FOR_CLUSTER) & (norm > 1e-12)


def _try_kmeans_grid(x: np.ndarray, logger) -> Tuple[KMeans, pd.DataFrame]:
    n = x.shape[0]
    if n < 2:
        raise ValueError("可用于聚类的数据不足 2 条。")
    fixed_k = getattr(config, "Q1_FIXED_K", None)
    if fixed_k:
        k = min(max(2, int(fixed_k)), n - 1)
        logger.info("使用配置固定 K：K=%d，可聚类文档数=%d", k, n)
        model = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=config.KMEANS_N_INIT, max_iter=config.KMEANS_MAX_ITER, algorithm="lloyd")
        labels = model.fit_predict(x)
        metrics = pd.DataFrame(
            [
                {
                    "k": k,
                    "selected_by": "config.Q1_FIXED_K",
                    "silhouette_score": float(silhouette_score(x, labels, metric="cosine")) if n > k and len(set(labels)) > 1 else np.nan,
                    "calinski_harabasz_score": float(calinski_harabasz_score(x, labels)) if len(set(labels)) > 1 else np.nan,
                    "davies_bouldin_score": float(davies_bouldin_score(x, labels)) if len(set(labels)) > 1 else np.nan,
                    "combined_score": np.nan,
                    "cluster_sizes": str(pd.Series(labels).value_counts().sort_index().to_dict()),
                }
            ]
        )
        return model, metrics
    max_k = min(max(config.K_RANGE), n - 1)
    min_k = min(config.K_RANGE)
    if max_k < 2:
        max_k = 2
    if min_k > max_k:
        min_k = 2
    k_values = [k for k in config.K_RANGE if 2 <= k <= max_k]
    if not k_values:
        k_values = [min(max(2, int(np.sqrt(n))), max_k)]

    rows: List[Dict[str, Any]] = []
    models: Dict[int, KMeans] = {}
    logger.info("开始 KMeans 网格搜索：K=%s，可聚类文档数=%d", k_values, n)
    for k in k_values:
        try:
            model = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=config.KMEANS_N_INIT, max_iter=config.KMEANS_MAX_ITER, algorithm="lloyd")
            labels = model.fit_predict(x)
            if len(set(labels)) < 2:
                continue
            sil = silhouette_score(x, labels, metric="cosine") if n > k else np.nan
            ch = calinski_harabasz_score(x, labels)
            db = davies_bouldin_score(x, labels)
            sizes = pd.Series(labels).value_counts().sort_index().to_dict()
            rows.append(
                {
                    "k": k,
                    "silhouette_score": float(sil),
                    "calinski_harabasz_score": float(ch),
                    "davies_bouldin_score": float(db),
                    "cluster_size_min": int(min(sizes.values())),
                    "cluster_size_max": int(max(sizes.values())),
                    "cluster_sizes": str(sizes),
                }
            )
            models[k] = model
        except Exception as exc:
            logger.warning("K=%d 聚类或指标计算失败：%s", k, exc)

    metrics = pd.DataFrame(rows)
    if len(metrics) == 0:
        k = min(max(2, int(np.sqrt(n))), max_k)
        model = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=config.KMEANS_N_INIT, max_iter=config.KMEANS_MAX_ITER, algorithm="lloyd").fit(x)
        metrics = pd.DataFrame([{"k": k, "combined_score": 0.0, "note": "fallback"}])
        return model, metrics

    # 将三个指标归一化综合：silhouette 和 CH 越高越好，DB 越低越好。
    def _minmax(series: pd.Series, reverse: bool = False) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce")
        if s.max() == s.min():
            out = pd.Series([0.5] * len(s), index=s.index)
        else:
            out = (s - s.min()) / (s.max() - s.min())
        return 1 - out if reverse else out

    metrics["sil_norm"] = _minmax(metrics["silhouette_score"])
    metrics["ch_norm"] = _minmax(metrics["calinski_harabasz_score"])
    metrics["db_norm"] = _minmax(metrics["davies_bouldin_score"], reverse=True)
    metrics["combined_score"] = 0.45 * metrics["sil_norm"] + 0.30 * metrics["ch_norm"] + 0.25 * metrics["db_norm"]
    best_k = int(metrics.sort_values(["combined_score", "silhouette_score"], ascending=False).iloc[0]["k"])
    logger.info("K 选择完成：best_k=%d，指标表：%s", best_k, metrics[["k", "combined_score", "silhouette_score", "davies_bouldin_score"]].to_dict("records"))
    return models[best_k], metrics


def _aggregate_keywords(rows: pd.DataFrame, topn: int) -> List[str]:
    cnt: Counter[str] = Counter()
    for kw_str in rows.get("keywords", pd.Series(dtype=str)).fillna("").astype(str):
        for kw in filter_informative_keywords(parse_keywords(kw_str)):
            if kw:
                cnt[kw] += 1
    if not cnt:
        for text in rows.get("business_keywords", pd.Series(dtype=str)).fillna("").astype(str):
            for kw in filter_informative_keywords(parse_keywords(text)):
                cnt[kw] += 1
    return [w for w, _ in cnt.most_common(topn)]


def _fallback_theme_name(top_keywords: List[str], rows: pd.DataFrame | None, label: int) -> str:
    kw_text = " ".join(top_keywords)
    ext_dist: Dict[str, int] = {}
    if rows is not None and "file_ext" in rows.columns and len(rows):
        ext_dist = rows["file_ext"].fillna("").astype(str).str.lower().value_counts().to_dict()
    total = max(sum(ext_dist.values()), 1)
    image_share = sum(ext_dist.get(ext, 0) for ext in [".jpg", ".jpeg", ".png"]) / total
    txt_share = ext_dist.get(".txt", 0) / total
    office_share = sum(ext_dist.get(ext, 0) for ext in [".docx", ".pdf", ".xlsx", ".xls"]) / total

    if any(w in kw_text for w in ["图片", "图像", "编号", "名称", "下载", "索引"]) and txt_share >= 0.35:
        return "图片索引与下载元数据"
    if image_share >= 0.35 or any(w in kw_text for w in ["统计", "年鉴", "指标", "地区", "人口", "指数", "生产总值", "总值"]):
        return "统计指标与年鉴表格"
    if office_share >= 0.20 or any(w in kw_text for w in ["报告", "方案", "通知", "建设", "发展", "任务", "年度"]):
        return "综合政务与业务材料"
    return f"综合历史文件主题{label + 1}"


def _auto_theme_name(top_keywords: List[str], used_names: Dict[str, int], label: int, rows: pd.DataFrame | None = None) -> str:
    scores: Dict[str, int] = {}
    display_keywords = filter_informative_keywords(top_keywords)
    kw_text = " ".join(display_keywords)
    for theme, words in config.THEME_RULES.items():
        score = sum(1 for w in words if w and w in kw_text)
        scores[theme] = score
    best_theme, best_score = max(scores.items(), key=lambda kv: kv[1]) if scores else ("", 0)
    if best_score <= 0:
        base = _fallback_theme_name(display_keywords, rows, label)
    else:
        base = best_theme
    used_names[base] = used_names.get(base, 0) + 1
    if used_names[base] > 1:
        return f"{base}-{used_names[base]}"
    return base


def _manual_category_value(setting_name: str, label: int, category_id: str) -> str:
    mapping = getattr(config, setting_name, {}) or {}
    if not isinstance(mapping, dict):
        return ""
    for key in (label, str(label), category_id):
        value = mapping.get(key)
        if value:
            return safe_str(value)
    return ""


def _representatives(x: np.ndarray, labels: np.ndarray, centers: np.ndarray, local_indices: np.ndarray, df: pd.DataFrame, label: int) -> Tuple[List[str], Dict[int, float]]:
    members = np.where(labels == label)[0]
    if len(members) == 0:
        return [], {}
    sims = cosine_similarity_matrix(x[members], centers[label]).ravel()
    order = np.argsort(-sims)
    reps: List[str] = []
    sim_map: Dict[int, float] = {}
    for rank_idx in order:
        local = members[rank_idx]
        global_idx = int(local_indices[local])
        sim_map[global_idx] = float(sims[rank_idx])
        if len(reps) < config.REPRESENTATIVE_FILES_PER_CATEGORY:
            file_name = safe_str(df.loc[global_idx, "file_name"])
            title = safe_str(df.loc[global_idx, "title_guess"])
            reps.append(f"{file_name}({title[:30]})")
    return reps, sim_map


def run_q1_clustering(features_df: pd.DataFrame | None = None, vectors: np.ndarray | None = None, force: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """执行问题一：仅使用数据集1建立分类体系。"""
    ensure_dirs()
    logger = get_logger("clustering_q1")
    features_df, vectors = _load_features_vectors(features_df, vectors)

    mask = _valid_dataset1_mask(features_df, vectors)
    valid_indices = np.where(mask)[0]
    x = vectors[valid_indices]
    if len(valid_indices) < 2:
        raise ValueError("数据集1可用于聚类的文本过少，请检查文本抽取结果或启用 OCR。")

    x = normalize(x, norm="l2")
    model, k_metrics = _try_kmeans_grid(x, logger)
    labels = model.predict(x)
    k = model.n_clusters

    # 以实际成员均值作为类别中心，便于后续余弦相似度归类。
    centers: List[np.ndarray] = []
    for label in range(k):
        members = x[labels == label]
        if len(members) == 0:
            centers.append(model.cluster_centers_[label])
        else:
            centers.append(members.mean(axis=0))
    centers_arr = normalize(np.vstack(centers), norm="l2")

    df1 = features_df[features_df["dataset_name"].astype(str).eq("dataset1_history")].copy()
    df1["category_id"] = "UNCLASSIFIED"
    df1["category_name"] = "未进入主题聚类"
    df1["topic_description"] = "该文件已保留在统一索引中，但清洗后语义词稀疏、向量为空或文本为空，未纳入 KMeans 主题中心训练。"
    df1["cluster_similarity"] = 0.0
    basis_src = df1["error_message"] if "error_message" in df1.columns else pd.Series("", index=df1.index)
    df1["classification_basis"] = basis_src.fillna("").astype(str)
    if len(df1):
        text_len_src = pd.to_numeric(df1.get("text_length", 0), errors="coerce").fillna(0)
        df1.loc[:, "classification_basis"] = [
            f"未纳入主题聚类；read_status={safe_str(status)}；text_length={int(text_len)}；原因=清洗后可用语义向量为空或文本为空"
            for status, text_len in zip(df1.get("read_status", pd.Series("", index=df1.index)), text_len_src)
        ]

    used_names: Dict[str, int] = {}
    summary_rows: List[Dict[str, Any]] = []
    category_meta: List[Dict[str, Any]] = []
    all_sim_map: Dict[int, float] = {}

    global_to_dataset1_index = {global_idx: df1.index.get_loc(global_idx) for global_idx in df1.index}
    for label in range(k):
        member_local = np.where(labels == label)[0]
        member_global = valid_indices[member_local]
        rows = features_df.loc[member_global].copy()
        top_keywords = _aggregate_keywords(rows, config.TOP_KEYWORDS_PER_CATEGORY)
        category_id = f"C{label + 1:02d}"
        manual_name = _manual_category_value("Q1_MANUAL_CATEGORY_NAMES", label, category_id)
        cat_name = manual_name or _auto_theme_name(top_keywords, used_names, label, rows)
        manual_note = _manual_category_value("Q1_MANUAL_CATEGORY_NOTES", label, category_id)
        reps, sim_map = _representatives(x, labels, centers_arr, valid_indices, features_df, label)
        all_sim_map.update(sim_map)
        if manual_note:
            topic_desc = (
                f"该类别共包含 {len(rows)} 个历史文件，人工结合代表文件归纳为“{cat_name}”：{manual_note}"
                f"关键词集中于“{'、'.join(top_keywords[:8])}”，代表文件包括：{'；'.join(reps[:3])}。"
            )
        else:
            topic_desc = (
                f"该类别共包含 {len(rows)} 个历史文件，关键词集中于“{'、'.join(top_keywords[:8])}”，"
                f"代表文件包括：{'；'.join(reps[:3])}。综合判断可命名为“{cat_name}”。"
            )
        file_type_dist = rows.get("file_ext", pd.Series(dtype=str)).fillna("").astype(str).value_counts().to_dict()
        summary_rows.append(
            {
                "category_id": category_id,
                "category_label": int(label),
                "category_name": cat_name,
                "document_count": int(len(rows)),
                "percentage_in_dataset1_valid": round(len(rows) / len(valid_indices), 4),
                "top_keywords": "，".join(top_keywords),
                "representative_files": "；".join(reps),
                "topic_description": topic_desc,
                "avg_text_length": round(pd.to_numeric(rows.get("text_length", 0), errors="coerce").fillna(0).mean(), 2),
                "file_type_distribution": str(file_type_dist),
            }
        )
        category_meta.append(
            {
                "category_id": category_id,
                "category_label": int(label),
                "category_name": cat_name,
                "top_keywords": top_keywords,
                "topic_description": topic_desc,
                "representative_files": reps,
            }
        )
        for global_idx in member_global:
            if global_idx not in df1.index:
                continue
            kw = safe_str(features_df.loc[global_idx, "keywords"])
            basis = f"与类别中心余弦相似度={all_sim_map.get(int(global_idx), 0.0):.4f}；文档关键词={kw}；类别关键词={'，'.join(top_keywords[:10])}"
            df1.loc[global_idx, "category_id"] = category_id
            df1.loc[global_idx, "category_name"] = cat_name
            df1.loc[global_idx, "topic_description"] = topic_desc
            df1.loc[global_idx, "cluster_similarity"] = round(all_sim_map.get(int(global_idx), 0.0), 6)
            df1.loc[global_idx, "classification_basis"] = basis

    category_summary = pd.DataFrame(summary_rows).sort_values("category_id").reset_index(drop=True)
    q1_cols = [
        "file_id",
        "file_name",
        "file_path",
        "file_ext",
        "file_size",
        "read_status",
        "need_ocr",
        "text_length",
        "title_guess",
        "category_id",
        "category_name",
        "keywords",
        "summary",
        "structure_sheet_count",
        "structure_page_count",
        "structure_paragraph_count",
        "structure_table_count",
        "structure_row_count",
        "structure_col_count",
        "structure_numeric_cell_ratio",
        "structure_text_cell_ratio",
        "structure_source",
        "cluster_similarity",
        "classification_basis",
        "topic_description",
    ]
    q1_cols = [c for c in q1_cols if c in df1.columns]
    q1_out = df1[q1_cols].sort_values(["category_id", "cluster_similarity"], ascending=[True, False]).reset_index(drop=True)

    save_excel_sheets({"dataset1_classification": q1_out}, config.Q1_CLASSIFICATION_XLSX)
    save_excel_sheets({"category_summary": category_summary, "k_selection_metrics": k_metrics}, config.Q1_CATEGORY_SUMMARY_XLSX)
    joblib.dump(model, config.Q1_MODEL_PATH)
    np.save(config.Q1_CATEGORY_CENTERS_PATH, centers_arr.astype("float32"))
    save_json({"best_k": int(k), "categories": category_meta}, config.Q1_CATEGORY_META_PATH)
    logger.info("问题一完成：%s, %s；best_k=%d", config.Q1_CLASSIFICATION_XLSX, config.Q1_CATEGORY_SUMMARY_XLSX, k)
    return q1_out, category_summary, centers_arr


if __name__ == "__main__":
    run_q1_clustering()
