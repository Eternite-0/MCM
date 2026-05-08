# -*- coding: utf-8 -*-
"""特征工程与文档向量构建。"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.random_projection import SparseRandomProjection
from sklearn.preprocessing import normalize

import config
from src.utils import (
    clean_text_for_model,
    contains_any,
    ensure_dirs,
    filter_informative_keywords,
    get_logger,
    is_noise_keyword,
    load_json,
    matched_keywords,
    merge_spaced_chinese_ocr,
    normalize_text,
    parse_keywords,
    regex_flags,
    save_df_csv,
    save_json,
    safe_str,
    truncate_text,
)

try:
    import jieba  # type: ignore
except Exception:  # pragma: no cover
    jieba = None

CHINESE_RE = re.compile(r"[\u4e00-\u9fff]+")
TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z][A-Za-z0-9_\-]+|\d+(?:\.\d+)?")
SENT_SPLIT_RE = re.compile(r"[。！？!?；;\n]+")


def tokenize_zh(text: str) -> List[str]:
    """中文友好分词。

    优先 jieba；没有 jieba 时退化为轻量中文 2 字符 ngram + 英文数字 token。
    为避免长 PDF 导致向量化过慢，会限制每篇文档的最大 token 数。
    """
    text = clean_text_for_model(text)
    stopwords = getattr(config, "STOPWORDS", set())
    max_tokens = int(getattr(config, "MAX_TOKENS_PER_DOC", 2500))
    tokens: List[str] = []

    def _finalize(vals: List[str]) -> List[str]:
        if len(vals) <= max_tokens:
            return vals
        # 保留顺序去重，减少超长文档的重复 ngram。
        seen = set()
        compact: List[str] = []
        for v in vals:
            if v not in seen:
                compact.append(v)
                seen.add(v)
            if len(compact) >= max_tokens:
                break
        return compact

    if jieba is not None:
        for tok in jieba.lcut(text):
            tok = normalize_text(tok)
            if not tok or tok in stopwords:
                continue
            if is_noise_keyword(tok):
                continue
            if len(tok) < getattr(config, "MIN_TOKEN_LEN", 2):
                continue
            if tok.isdigit():
                continue
            tokens.append(tok)
            if len(tokens) >= max_tokens * 2:
                break
        return _finalize(tokens)

    for chunk in TOKEN_RE.findall(text):
        chunk = chunk.strip()
        if not chunk or chunk in stopwords:
            continue
        if is_noise_keyword(chunk):
            continue
        if CHINESE_RE.fullmatch(chunk) and len(chunk) > 4:
            # 步长为 1 的 2-gram 已能保留主要语义，避免再叠加 3-gram 导致过慢。
            for i in range(0, len(chunk) - 1):
                gram = chunk[i : i + 2]
                if gram not in stopwords:
                    tokens.append(gram)
                if len(tokens) >= max_tokens * 2:
                    return _finalize(tokens)
        elif len(chunk) >= getattr(config, "MIN_TOKEN_LEN", 2) and not chunk.isdigit():
            tokens.append(chunk)
        if len(tokens) >= max_tokens * 2:
            break
    return _finalize(tokens)


def _simple_summary(text: str, max_chars: int = 220) -> str:
    text = normalize_text(text)
    if not text:
        return ""
    sents = [normalize_text(x) for x in SENT_SPLIT_RE.split(text) if normalize_text(x)]
    if not sents:
        return truncate_text(text, max_chars)
    summary = "。".join(sents[:2])
    return truncate_text(summary, max_chars)


def _business_keyword_features(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    matched_all: List[str] = []
    matched_categories: List[str] = []
    for cat, words in config.BUSINESS_KEYWORDS.items():
        found = matched_keywords(text, words, max_items=20)
        out[f"kw_{cat}"] = "，".join(found)
        out[f"has_kw_{cat}"] = bool(found)
        if found:
            matched_categories.append(cat)
            matched_all.extend(found)
    out["has_business_keyword"] = bool(matched_all)
    out["business_keyword_categories"] = "，".join(matched_categories)
    out["business_keywords"] = "，".join(dict.fromkeys(matched_all))
    return out


def _empty_structure_features() -> Dict[str, Any]:
    return {
        "structure_sheet_count": 0,
        "structure_page_count": 0,
        "structure_paragraph_count": 0,
        "structure_heading_count": 0,
        "structure_table_count": 0,
        "structure_row_count": 0,
        "structure_col_count": 0,
        "structure_empty_row_count": 0,
        "structure_missing_cell_ratio": 0.0,
        "structure_numeric_cell_ratio": 0.0,
        "structure_text_cell_ratio": 0.0,
        "structure_numeric_token_ratio": 0.0,
        "structure_text_token_ratio": 0.0,
        "structure_pipe_separator_count": 0,
        "structure_source": "",
    }


def _token_structure_features(text: str) -> Dict[str, Any]:
    tokens = TOKEN_RE.findall(text)
    numeric_tokens = [t for t in tokens if re.fullmatch(r"\d+(?:\.\d+)?", t)]
    text_tokens = [t for t in tokens if CHINESE_RE.search(t) or re.search(r"[A-Za-z]", t)]
    denom = max(len(tokens), 1)
    return {
        "structure_numeric_token_ratio": round(len(numeric_tokens) / denom, 6),
        "structure_text_token_ratio": round(len(text_tokens) / denom, 6),
        "structure_pipe_separator_count": text.count("|"),
    }


def _parse_excel_markers(text: str) -> Dict[str, Any]:
    out = _empty_structure_features()
    matches = re.findall(r"\[SHEET\s+([^\]]+)\]\s*rows=(\d+)\s+cols=(\d+)", text, flags=re.IGNORECASE)
    if not matches:
        return out
    rows = [int(r) for _, r, _ in matches]
    cols = [int(c) for _, _, c in matches]
    out.update(
        {
            "structure_sheet_count": len(matches),
            "structure_table_count": len(matches),
            "structure_row_count": int(sum(rows)),
            "structure_col_count": int(max(cols) if cols else 0),
            "structure_source": "excel_text_markers",
        }
    )
    return out


def _cell_type_stats(df: pd.DataFrame) -> Tuple[int, int, int, int, int]:
    if df is None or df.size == 0:
        return 0, 0, 0, 0, 0
    raw = df.copy()
    empty_mask = raw.isna() | raw.astype(str).apply(lambda col: col.str.strip().eq(""))
    missing = int(empty_mask.sum().sum())
    empty_rows = int(empty_mask.all(axis=1).sum())
    values = raw.mask(empty_mask).stack(dropna=True).astype(str).str.strip()
    nonempty = int(len(values))
    if nonempty == 0:
        return int(raw.size), missing, empty_rows, 0, 0
    numeric_ready = values.str.replace(",", "", regex=False).str.replace("%", "", regex=False)
    numeric_count = int(pd.to_numeric(numeric_ready, errors="coerce").notna().sum())
    text_count = max(nonempty - numeric_count, 0)
    return int(raw.size), missing, empty_rows, numeric_count, text_count


def _excel_structure_features(path: Path) -> Dict[str, Any]:
    out = _empty_structure_features()
    sheets = pd.read_excel(path, sheet_name=None, dtype=str, nrows=getattr(config, "MAX_EXCEL_ROWS_PER_SHEET", None))
    total_cells = 0
    missing_cells = 0
    empty_rows = 0
    numeric_cells = 0
    text_cells = 0
    row_count = 0
    max_cols = 0
    for _, df in sheets.items():
        if df is None:
            continue
        max_cols_cfg = getattr(config, "MAX_EXCEL_COLS_PER_SHEET", None)
        if max_cols_cfg and df.shape[1] > int(max_cols_cfg):
            df = df.iloc[:, : int(max_cols_cfg)]
        row_count += int(df.shape[0])
        max_cols = max(max_cols, int(df.shape[1]))
        cells, missing, empty, numeric, text = _cell_type_stats(df)
        total_cells += cells
        missing_cells += missing
        empty_rows += empty
        numeric_cells += numeric
        text_cells += text
    denom = max(total_cells, 1)
    nonempty = max(total_cells - missing_cells, 1)
    out.update(
        {
            "structure_sheet_count": len(sheets),
            "structure_table_count": len(sheets),
            "structure_row_count": row_count,
            "structure_col_count": max_cols,
            "structure_empty_row_count": empty_rows,
            "structure_missing_cell_ratio": round(missing_cells / denom, 6),
            "structure_numeric_cell_ratio": round(numeric_cells / nonempty, 6),
            "structure_text_cell_ratio": round(text_cells / nonempty, 6),
            "structure_source": "excel_workbook",
        }
    )
    return out


def _docx_structure_features(path: Path) -> Dict[str, Any]:
    out = _empty_structure_features()
    from docx import Document

    doc = Document(str(path))
    paragraphs = [p for p in doc.paragraphs if normalize_text(p.text)]
    heading_count = 0
    for para in paragraphs:
        style_name = normalize_text(getattr(getattr(para, "style", None), "name", ""))
        if style_name.lower().startswith("heading") or "标题" in style_name:
            heading_count += 1
    row_count = 0
    max_cols = 0
    for table in doc.tables:
        row_count += len(table.rows)
        for row in table.rows:
            max_cols = max(max_cols, len(row.cells))
    out.update(
        {
            "structure_paragraph_count": len(paragraphs),
            "structure_heading_count": heading_count,
            "structure_table_count": len(doc.tables),
            "structure_row_count": row_count,
            "structure_col_count": max_cols,
            "structure_source": "docx_document",
        }
    )
    return out


def _pdf_page_count(path: Path) -> int:
    try:
        import fitz  # type: ignore

        with fitz.open(str(path)) as doc:
            return int(len(doc))
    except Exception:
        try:
            from pypdf import PdfReader

            return int(len(PdfReader(str(path)).pages))
        except Exception:
            return 0


def _structure_features(row: pd.Series, text: str, model_text: str) -> Dict[str, Any]:
    out = _empty_structure_features()
    ext = safe_str(row.get("file_ext", "")).lower()
    source_kind = safe_str(row.get("source_kind", ""))
    file_path = safe_str(row.get("file_path", ""))
    path = Path(file_path) if file_path and "#" not in file_path else None

    out.update(_token_structure_features(model_text or text))
    if source_kind == "record" or ext == ".record":
        field_count = sum(bool(normalize_text(row.get(c, ""))) for c in ["record_id", "title_field", "time_info", "inline_text"])
        out.update(
            {
                "structure_paragraph_count": max(1, len([x for x in SENT_SPLIT_RE.split(model_text) if normalize_text(x)])),
                "structure_col_count": field_count,
                "structure_source": "semi_structured_record",
            }
        )
        return out

    if ext in {".xlsx", ".xls"}:
        marker_features = _parse_excel_markers(text)
        out.update({k: v for k, v in marker_features.items() if v not in ("", 0, 0.0)})
        if path is not None and path.exists():
            try:
                excel_features = _excel_structure_features(path)
                out.update(excel_features)
            except Exception:
                if not out.get("structure_source"):
                    out["structure_source"] = "excel_structure_failed"
        return out

    if ext == ".docx":
        if path is not None and path.exists():
            try:
                out.update(_docx_structure_features(path))
            except Exception:
                out["structure_source"] = "docx_structure_failed"
        if not out["structure_paragraph_count"]:
            out["structure_paragraph_count"] = max(1, len([x for x in SENT_SPLIT_RE.split(model_text) if normalize_text(x)]))
        return out

    if ext == ".pdf":
        if path is not None and path.exists():
            out["structure_page_count"] = _pdf_page_count(path)
        out["structure_paragraph_count"] = len([x for x in SENT_SPLIT_RE.split(model_text) if normalize_text(x)])
        out["structure_source"] = "pdf_pages_and_text"
        return out

    if ext == ".txt":
        out["structure_paragraph_count"] = max(1, len([x for x in SENT_SPLIT_RE.split(model_text) if normalize_text(x)]))
        out["structure_source"] = "plain_text"
        return out

    if ext in {".jpg", ".jpeg", ".png"}:
        out["structure_source"] = "image_ocr_text"
        return out
    return out


def _hash_source(df: pd.DataFrame) -> str:
    keys = [f"preprocess={getattr(config, 'FEATURE_PREPROCESSING_VERSION', 'v1')}"]
    for _, r in df.iterrows():
        keys.append(f"{r.get('file_id','')}|{r.get('dataset_name','')}|{r.get('text_length','')}|{r.get('read_status','')}")
    raw = "\n".join(keys)
    return hashlib.md5(raw.encode("utf-8", errors="ignore")).hexdigest()


def _load_full_text_from_cache(df: pd.DataFrame) -> pd.DataFrame:
    """若 cache 中存在完整文本，则覆盖 CSV 中可能被截断的文本。"""
    out = df.copy()
    full_texts: List[str] = []
    for _, row in out.iterrows():
        file_id = safe_str(row.get("file_id", ""))
        safe_id = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in file_id)
        cpath = Path(config.EXTRACTION_CACHE_DIR) / f"{safe_id}.json"
        if cpath.exists():
            obj = load_json(cpath, default={}) or {}
            full_texts.append(safe_str(obj.get("extracted_text", row.get("extracted_text", ""))))
        else:
            full_texts.append(safe_str(row.get("extracted_text", "")))
    out["extracted_text"] = full_texts
    out["text_length"] = out["extracted_text"].map(lambda x: len(normalize_text(x)))
    return out


def _build_base_features(file_index_df: pd.DataFrame) -> pd.DataFrame:
    df = _load_full_text_from_cache(file_index_df)
    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        text = normalize_text(row.get("extracted_text", ""))
        title = normalize_text(row.get("title_guess", ""))
        raw_model_text = normalize_text(f"{title} {text}")
        compact_text = merge_spaced_chinese_ocr(raw_model_text)
        model_text = clean_text_for_model(compact_text)
        flags = regex_flags(compact_text)
        business = _business_keyword_features(compact_text)
        structure = _structure_features(row, text, model_text)
        rows.append(
            {
                **row.to_dict(),
                "extracted_text": truncate_text(text, config.OUTPUT_TEXT_MAX_CHARS),
                "text_for_model": model_text[: config.MODEL_TEXT_MAX_CHARS],
                "model_text_clean_length": len(model_text),
                "file_type_feature": safe_str(row.get("file_ext", "")).lower(),
                "text_length": len(text),
                "has_date": flags["has_date"],
                "has_amount": flags["has_amount"],
                "has_url": flags["has_url"],
                "date_examples": flags["date_examples"],
                "amount_examples": flags["amount_examples"],
                "url_examples": flags["url_examples"],
                **business,
                **structure,
                "summary": _simple_summary(model_text),
            }
        )
    return pd.DataFrame(rows)


def _fit_tfidf(features_df: pd.DataFrame, logger) -> Tuple[TfidfVectorizer, Any, List[str]]:
    fit_corpus = safe_str(getattr(config, "TFIDF_FIT_CORPUS", "history")).lower()
    if fit_corpus == "all":
        train_df = features_df[
            features_df["text_for_model"].map(lambda x: len(safe_str(x))) >= config.MIN_TEXT_LENGTH_FOR_CLUSTER
        ].copy()
    else:
        train_df = features_df[
            (features_df["dataset_name"] == "dataset1_history")
            & (features_df["text_for_model"].map(lambda x: len(safe_str(x))) >= config.MIN_TEXT_LENGTH_FOR_CLUSTER)
        ].copy()
    if len(train_df) == 0:
        train_df = features_df.copy()
    train_texts = train_df["text_for_model"].fillna("").astype(str).tolist()
    logger.info("拟合 TF-IDF：fit_corpus=%s，训练文本 %d 条，max_features=%s", fit_corpus, len(train_texts), config.TFIDF_MAX_FEATURES)
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_zh,
        token_pattern=None,
        lowercase=False,
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        min_df=config.TFIDF_MIN_DF,
        max_df=config.TFIDF_MAX_DF,
    )
    vectorizer.fit(train_texts)
    matrix = vectorizer.transform(features_df["text_for_model"].fillna("").astype(str).tolist())
    terms = list(vectorizer.get_feature_names_out())
    joblib.dump(vectorizer, config.TFIDF_VECTORIZER_PATH)
    return vectorizer, matrix, terms


def _top_tfidf_keywords(matrix, terms: List[str], topn: int) -> List[str]:
    keywords: List[str] = []
    for i in range(matrix.shape[0]):
        row = matrix.getrow(i)
        if row.nnz == 0:
            keywords.append("")
            continue
        candidate_n = min(row.nnz, max(topn * 5, topn))
        pairs = sorted(zip(row.indices, row.data), key=lambda x: x[1], reverse=True)[:candidate_n]
        kws = filter_informative_keywords([terms[idx] for idx, _ in pairs if idx < len(terms)])[:topn]
        keywords.append("，".join(kws))
    return keywords


def _try_sentence_transformers(texts: List[str], logger) -> Tuple[np.ndarray, Dict[str, Any]] | Tuple[None, Dict[str, Any]]:
    if not getattr(config, "USE_SENTENCE_TRANSFORMER", True):
        return None, {"vector_model": "tfidf_svd", "reason": "USE_SENTENCE_TRANSFORMER=False"}
    try:
        if not getattr(config, "ALLOW_MODEL_DOWNLOAD", False):
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        model_kwargs = {"cache_folder": str(Path(config.CACHE_DIR) / "sentence_transformers")}
        try:
            model = SentenceTransformer(config.ST_MODEL_NAME, local_files_only=not config.ALLOW_MODEL_DOWNLOAD, **model_kwargs)
        except TypeError:
            model = SentenceTransformer(config.ST_MODEL_NAME, **model_kwargs)
        logger.info("加载 sentence-transformers 模型成功：%s", config.ST_MODEL_NAME)
        vectors = model.encode(
            texts,
            batch_size=config.ST_BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        meta = {
            "vector_model": "sentence_transformers",
            "st_model_name": config.ST_MODEL_NAME,
            "dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        }
        return vectors.astype("float32"), meta
    except Exception as exc:
        logger.warning("sentence-transformers 不可用，自动退化为 TF-IDF/SVD。原因：%s", exc)
        return None, {"vector_model": "tfidf_svd", "fallback_reason": str(exc)}


def _build_tfidf_svd_vectors(tfidf_matrix, logger) -> Tuple[np.ndarray, Dict[str, Any]]:
    """TF-IDF fallback 向量。

    比赛本地环境不一定能下载 sentence-transformers。这里采用 TF-IDF + 随机投影作为
    稳定、快速、可复现的语义近似向量；若文档/词项过少则直接使用 dense TF-IDF。
    随机投影比 SVD 更快，也避免部分 Windows/BLAS 环境中 SVD 长时间卡住。
    """
    n_docs, n_terms = tfidf_matrix.shape
    if n_docs == 0 or n_terms == 0:
        return np.zeros((n_docs, 1), dtype="float32"), {"vector_model": "empty", "dim": 1}
    n_components = min(int(config.TFIDF_SVD_DIM), max(2, n_docs - 1), max(2, n_terms - 1))
    if n_components >= 2 and n_terms > n_components:
        reducer_name = safe_str(getattr(config, "TFIDF_REDUCER", "svd")).lower()
        if reducer_name == "svd":
            try:
                logger.info("构建 TF-IDF/TruncatedSVD(LSA) 语义向量：n_components=%d", n_components)
                reducer = TruncatedSVD(n_components=n_components, random_state=config.RANDOM_STATE, algorithm="randomized", n_iter=7)
                dense = reducer.fit_transform(tfidf_matrix)
                dense = normalize(dense, norm="l2")
                joblib.dump(reducer, config.SVD_MODEL_PATH)
                meta = {
                    "vector_model": "tfidf_lsa_svd",
                    "dim": int(dense.shape[1]),
                    "explained_variance_ratio_sum": float(np.sum(getattr(reducer, "explained_variance_ratio_", []))),
                    "note": "sentence-transformers 不可用时的 TF-IDF/LSA 语义退化方案",
                }
                return dense.astype("float32"), meta
            except Exception as exc:
                logger.warning("TruncatedSVD 构建失败，退化为 RandomProjection。原因：%s", exc)

        logger.info("构建 TF-IDF/RandomProjection 语义向量：n_components=%d", n_components)
        reducer = SparseRandomProjection(n_components=n_components, random_state=config.RANDOM_STATE, dense_output=True)
        dense = reducer.fit_transform(tfidf_matrix)
        dense = normalize(dense, norm="l2")
        joblib.dump(reducer, config.SVD_MODEL_PATH)
        meta = {
            "vector_model": "tfidf_random_projection",
            "dim": int(dense.shape[1]),
            "note": "TF-IDF 快速随机投影退化方案",
        }
        return dense.astype("float32"), meta
    logger.info("文档/词项过少，直接使用 dense TF-IDF 向量")
    dense = normalize(tfidf_matrix.toarray(), norm="l2")
    meta = {"vector_model": "tfidf_dense", "dim": int(dense.shape[1])}
    return dense.astype("float32"), meta


def _fill_missing_keywords_with_frequency(features_df: pd.DataFrame) -> pd.DataFrame:
    out = features_df.copy()
    if "keywords" not in out.columns:
        out["keywords"] = ""
    for i, row in out.iterrows():
        if safe_str(row.get("keywords", "")):
            continue
        tokens = tokenize_zh(safe_str(row.get("text_for_model", "")))
        cnt = Counter(tokens)
        kws = filter_informative_keywords([w for w, _ in cnt.most_common(config.TOP_KEYWORDS_PER_DOC * 2)])[: config.TOP_KEYWORDS_PER_DOC]
        out.at[i, "keywords"] = "，".join(kws)
    return out


def _build_metadata_matrix(features_df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """构造 D/S/B 元数据矩阵，与语义向量拼接形成综合特征 Xi=(D,S,K,B)。"""
    numeric_cols = [
        "file_size",
        "text_length",
        "model_text_clean_length",
        "keyword_count",
        "has_date",
        "has_amount",
        "has_url",
        "has_business_keyword",
        "structure_sheet_count",
        "structure_page_count",
        "structure_paragraph_count",
        "structure_heading_count",
        "structure_table_count",
        "structure_row_count",
        "structure_col_count",
        "structure_empty_row_count",
        "structure_missing_cell_ratio",
        "structure_numeric_cell_ratio",
        "structure_text_cell_ratio",
        "structure_numeric_token_ratio",
        "structure_text_token_ratio",
        "structure_pipe_separator_count",
    ]
    numeric_cols = [c for c in numeric_cols if c in features_df.columns]
    numeric_df = pd.DataFrame(index=features_df.index)
    for col in numeric_cols:
        series = features_df[col]
        if series.dtype == "bool":
            vals = series.astype(float)
        else:
            vals = pd.to_numeric(series, errors="coerce").fillna(0.0)
        if col in {"file_size", "text_length", "model_text_clean_length", "keyword_count", "structure_row_count", "structure_pipe_separator_count"}:
            vals = np.log1p(np.maximum(vals.astype(float), 0.0))
        numeric_df[col] = vals.astype(float)
    if len(numeric_df.columns):
        arr = numeric_df.to_numpy(dtype=float)
        max_abs = np.nanmax(np.abs(arr), axis=0)
        max_abs[max_abs < 1e-12] = 1.0
        numeric_arr = arr / max_abs
    else:
        numeric_arr = np.zeros((len(features_df), 0), dtype=float)

    cat_cols = [c for c in ["file_ext", "file_group", "source_kind", "structure_source"] if c in features_df.columns]
    cat_df = pd.get_dummies(features_df[cat_cols].fillna("").astype(str), prefix=cat_cols, dtype=float) if cat_cols else pd.DataFrame(index=features_df.index)
    cat_arr = cat_df.to_numpy(dtype=float) if len(cat_df.columns) else np.zeros((len(features_df), 0), dtype=float)
    matrix = np.hstack([numeric_arr, cat_arr]).astype("float32") if numeric_arr.shape[1] or cat_arr.shape[1] else np.zeros((len(features_df), 1), dtype="float32")
    matrix = normalize(matrix, norm="l2")
    names = numeric_cols + list(cat_df.columns)
    return matrix.astype("float32"), names


def _combine_text_metadata_vectors(text_vectors: np.ndarray, metadata_matrix: np.ndarray) -> np.ndarray:
    text_weight = float(getattr(config, "TEXT_VECTOR_WEIGHT", 0.85))
    metadata_weight = float(getattr(config, "METADATA_VECTOR_WEIGHT", 0.25))
    if text_vectors.shape[0] != metadata_matrix.shape[0]:
        raise ValueError("文本向量与元数据向量行数不一致。")
    combined = np.hstack([text_vectors * text_weight, metadata_matrix * metadata_weight]).astype("float32")
    return normalize(combined, norm="l2").astype("float32")


def build_features_and_vectors(file_index_df: pd.DataFrame | None = None, force: bool = False) -> Tuple[pd.DataFrame, np.ndarray]:
    """生成 features.csv 和 document_vectors.npy。"""
    ensure_dirs()
    logger = get_logger("feature_engineering")
    if file_index_df is None:
        if not Path(config.FILE_INDEX_CSV).exists():
            raise FileNotFoundError("找不到 outputs/file_index.csv，请先运行 extract_text。")
        file_index_df = pd.read_csv(config.FILE_INDEX_CSV, encoding="utf-8-sig")

    base_features = _build_base_features(file_index_df)
    source_hash = _hash_source(base_features)
    meta_old = load_json(config.VECTOR_META_PATH, default={}) or {}
    if (
        not force
        and Path(config.FEATURES_CSV).exists()
        and Path(config.DOCUMENT_VECTORS_NPY).exists()
        and meta_old.get("source_hash") == source_hash
    ):
        logger.info("命中特征/向量缓存，直接加载 outputs/features.csv 与 document_vectors.npy")
        features_df = pd.read_csv(config.FEATURES_CSV, encoding="utf-8-sig")
        vectors = np.load(config.DOCUMENT_VECTORS_NPY)
        return features_df, vectors

    vectorizer, tfidf_matrix, terms = _fit_tfidf(base_features, logger)
    base_features["keywords"] = _top_tfidf_keywords(tfidf_matrix, terms, config.TOP_KEYWORDS_PER_DOC)
    base_features = _fill_missing_keywords_with_frequency(base_features)
    base_features["keyword_count"] = base_features["keywords"].map(lambda x: len(parse_keywords(x)))

    texts = base_features["text_for_model"].fillna("").astype(str).tolist()
    text_vectors, vector_meta = _try_sentence_transformers(texts, logger)
    if text_vectors is None:
        text_vectors, vector_meta2 = _build_tfidf_svd_vectors(tfidf_matrix, logger)
        vector_meta.update(vector_meta2)
    metadata_matrix, metadata_feature_names = _build_metadata_matrix(base_features)
    vectors = _combine_text_metadata_vectors(text_vectors, metadata_matrix)
    vector_meta.update(
        {
            "text_vector_dim": int(text_vectors.shape[1]) if text_vectors.ndim == 2 else 0,
            "metadata_vector_dim": int(metadata_matrix.shape[1]) if metadata_matrix.ndim == 2 else 0,
            "combined_vector_dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
            "metadata_feature_names": metadata_feature_names,
            "text_vector_weight": float(getattr(config, "TEXT_VECTOR_WEIGHT", 0.85)),
            "metadata_vector_weight": float(getattr(config, "METADATA_VECTOR_WEIGHT", 0.25)),
        }
    )

    # 可解释性辅助特征。
    base_features["vector_norm"] = np.linalg.norm(vectors, axis=1) if len(vectors) else []
    base_features["text_empty_or_failed"] = base_features["read_status"].astype(str).isin(["read_failed", "empty_text", "unsupported", "need_ocr"])

    preferred = [
        "file_id",
        "dataset_name",
        "file_path",
        "file_name",
        "file_ext",
        "file_size",
        "extracted_text",
        "title_guess",
        "text_length",
        "need_ocr",
        "read_status",
        "error_message",
        "file_type_feature",
        "has_date",
        "has_amount",
        "has_url",
        "has_business_keyword",
        "business_keyword_categories",
        "business_keywords",
        "keywords",
        "summary",
        "text_for_model",
        "structure_sheet_count",
        "structure_page_count",
        "structure_paragraph_count",
        "structure_heading_count",
        "structure_table_count",
        "structure_row_count",
        "structure_col_count",
        "structure_empty_row_count",
        "structure_missing_cell_ratio",
        "structure_numeric_cell_ratio",
        "structure_text_cell_ratio",
        "structure_numeric_token_ratio",
        "structure_text_token_ratio",
        "structure_pipe_separator_count",
        "structure_source",
    ]
    cols = [c for c in preferred if c in base_features.columns] + [c for c in base_features.columns if c not in preferred]
    features_df = base_features[cols]

    save_df_csv(features_df, config.FEATURES_CSV)
    np.save(config.DOCUMENT_VECTORS_NPY, vectors)
    meta = {
        **vector_meta,
        "source_hash": source_hash,
        "n_docs": int(len(features_df)),
        "n_dataset1": int((features_df["dataset_name"] == "dataset1_history").sum()),
        "n_dataset2": int((features_df["dataset_name"] == "dataset2_new_files").sum()),
        "n_dataset3": int((features_df["dataset_name"] == "dataset3_new_records").sum()),
        "tfidf_terms": int(len(terms)),
        "feature_preprocessing_version": getattr(config, "FEATURE_PREPROCESSING_VERSION", "v1"),
        "tfidf_fit_corpus": getattr(config, "TFIDF_FIT_CORPUS", "history"),
        "tfidf_reducer": getattr(config, "TFIDF_REDUCER", "svd"),
    }
    save_json(meta, config.VECTOR_META_PATH)
    save_df_csv(features_df[["file_id", "dataset_name", "file_name", "text_length", "read_status"]], config.OUTPUT_DIR / "vector_index.csv")
    logger.info("特征工程完成：features=%s, vectors=%s, meta=%s", config.FEATURES_CSV, config.DOCUMENT_VECTORS_NPY, meta)
    return features_df, vectors


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="构建文本特征和文档向量")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_features_and_vectors(force=args.force)
