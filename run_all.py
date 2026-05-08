# -*- coding: utf-8 -*-
"""一键运行工程流水线。"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Set, Tuple

import numpy as np
import pandas as pd

import config
from src.build_index import build_file_index
from src.classify_q2 import run_q2_classification
from src.clustering_q1 import run_q1_clustering
from src.evaluate_q2 import run_q2_evaluation
from src.extract_text import extract_all
from src.feature_engineering import build_features_and_vectors
from src.optimize_q3 import run_q3_optimization
from src.utils import ensure_dirs, get_logger


def _parse_steps(raw: str) -> Set[str]:
    raw = (raw or "all").strip().lower()
    if raw == "all":
        return {"index", "extract", "features", "q1", "q2", "q2eval", "q3"}
    mapping = {
        "eval": "q2eval",
        "evaluate": "q2eval",
        "q2_eval": "q2eval",
        "classification": "q2",
        "cluster": "q1",
        "optimize": "q3",
    }
    steps = set()
    for item in raw.split(","):
        item = item.strip().lower()
        if not item:
            continue
        steps.add(mapping.get(item, item))
    valid = {"index", "extract", "features", "q1", "q2", "q2eval", "q3"}
    bad = steps - valid
    if bad:
        raise ValueError(f"未知 steps：{bad}；可选 {sorted(valid)} 或 all")
    return steps


def _need_prereq(steps: Set[str], target: str) -> bool:
    downstream = {
        "index": {"index", "extract", "features", "q1", "q2", "q2eval", "q3"},
        "extract": {"extract", "features", "q1", "q2", "q2eval", "q3"},
        "features": {"features", "q1", "q2", "q2eval", "q3"},
        "q1": {"q1", "q2", "q2eval", "q3"},
        "q2": {"q2", "q2eval", "q3"},
        "q2eval": {"q2eval"},
        "q3": {"q3"},
    }
    return bool(steps & downstream[target])


def _load_features_vectors() -> Tuple[pd.DataFrame, np.ndarray]:
    features = pd.read_csv(config.FEATURES_CSV, encoding="utf-8-sig")
    vectors = np.load(config.DOCUMENT_VECTORS_NPY)
    return features, vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="数维杯 B 题工程流水线")
    parser.add_argument("--mode", default=config.RUN_MODE_DEFAULT, choices=["sample", "full"], help="sample 使用样本 zip；full 递归处理本地完整数据集")
    parser.add_argument(
        "--steps",
        default="all",
        help="运行步骤：all 或逗号分隔的 index,extract,features,q1,q2,q2eval,q3。例如 --steps q1 或 --steps q2,q2eval",
    )
    parser.add_argument("--force", action="store_true", help="强制重跑抽取和特征向量")
    parser.add_argument("--force-extract", action="store_true", help="强制重做文本抽取缓存")
    parser.add_argument("--force-features", action="store_true", help="强制重做特征和向量缓存")
    parser.add_argument("--max-files", type=int, default=None, help="调试用：最多处理前 N 条索引。正式实验不要使用")
    args = parser.parse_args()

    ensure_dirs()
    logger = get_logger("run_all")
    steps = _parse_steps(args.steps)
    logger.info("启动流水线：mode=%s, steps=%s", args.mode, sorted(steps))

    index_df = None
    file_index_df = None
    features_df = None
    vectors = None
    q2_df = None

    # 下游需要但文件不存在时，自动补齐前置步骤。
    need_extract = "extract" in steps or (_need_prereq(steps, "extract") and not Path(config.FILE_INDEX_CSV).exists())
    need_features = "features" in steps or (_need_prereq(steps, "features") and (not Path(config.FEATURES_CSV).exists() or not Path(config.DOCUMENT_VECTORS_NPY).exists()))
    need_q1 = "q1" in steps or (_need_prereq(steps, "q1") and (not Path(config.Q1_CATEGORY_CENTERS_PATH).exists() or not Path(config.Q1_CATEGORY_META_PATH).exists()))
    need_q2 = "q2" in steps or (_need_prereq(steps, "q2") and not Path(config.Q2_CLASSIFICATION_XLSX).exists())

    if "index" in steps or need_extract:
        index_df = build_file_index(mode=args.mode, max_files=args.max_files)

    if need_extract:
        if index_df is None:
            index_df = build_file_index(mode=args.mode, max_files=args.max_files)
        file_index_df = extract_all(index_df, force=args.force or args.force_extract)
    elif Path(config.FILE_INDEX_CSV).exists():
        file_index_df = pd.read_csv(config.FILE_INDEX_CSV, encoding="utf-8-sig")

    if need_features:
        if file_index_df is None:
            if not Path(config.FILE_INDEX_CSV).exists():
                index_df = build_file_index(mode=args.mode, max_files=args.max_files)
                file_index_df = extract_all(index_df, force=args.force or args.force_extract)
            else:
                file_index_df = pd.read_csv(config.FILE_INDEX_CSV, encoding="utf-8-sig")
        features_df, vectors = build_features_and_vectors(file_index_df, force=args.force or args.force_features)
    elif Path(config.FEATURES_CSV).exists() and Path(config.DOCUMENT_VECTORS_NPY).exists():
        features_df, vectors = _load_features_vectors()

    if need_q1:
        if features_df is None or vectors is None:
            if not Path(config.FEATURES_CSV).exists() or not Path(config.DOCUMENT_VECTORS_NPY).exists():
                if file_index_df is None:
                    if not Path(config.FILE_INDEX_CSV).exists():
                        index_df = build_file_index(mode=args.mode, max_files=args.max_files)
                        file_index_df = extract_all(index_df, force=args.force or args.force_extract)
                    else:
                        file_index_df = pd.read_csv(config.FILE_INDEX_CSV, encoding="utf-8-sig")
                features_df, vectors = build_features_and_vectors(file_index_df, force=args.force or args.force_features)
            else:
                features_df, vectors = _load_features_vectors()
        run_q1_clustering(features_df, vectors, force=args.force)

    if need_q2:
        if features_df is None or vectors is None:
            features_df, vectors = _load_features_vectors()
        # 若 q1 缺失，自动先补齐。
        if not Path(config.Q1_CATEGORY_CENTERS_PATH).exists() or not Path(config.Q1_CATEGORY_META_PATH).exists():
            run_q1_clustering(features_df, vectors, force=args.force)
        q2_df = run_q2_classification(features_df, vectors)
    elif Path(config.Q2_CLASSIFICATION_XLSX).exists():
        try:
            q2_df = pd.read_excel(config.Q2_CLASSIFICATION_XLSX, sheet_name="new_data_classification")
        except Exception:
            q2_df = None

    if "q2eval" in steps:
        if q2_df is None:
            if not Path(config.Q2_CLASSIFICATION_XLSX).exists():
                if features_df is None or vectors is None:
                    features_df, vectors = _load_features_vectors()
                q2_df = run_q2_classification(features_df, vectors)
            else:
                q2_df = pd.read_excel(config.Q2_CLASSIFICATION_XLSX, sheet_name="new_data_classification")
        run_q2_evaluation(q2_df)

    if "q3" in steps:
        if q2_df is None:
            if not Path(config.Q2_CLASSIFICATION_XLSX).exists():
                if features_df is None or vectors is None:
                    features_df, vectors = _load_features_vectors()
                if not Path(config.Q1_CATEGORY_CENTERS_PATH).exists() or not Path(config.Q1_CATEGORY_META_PATH).exists():
                    run_q1_clustering(features_df, vectors, force=args.force)
                q2_df = run_q2_classification(features_df, vectors)
            else:
                q2_df = pd.read_excel(config.Q2_CLASSIFICATION_XLSX, sheet_name="new_data_classification")
        run_q3_optimization(q2_df, mode=args.mode)

    logger.info("流水线运行结束。主要结果位于：%s", config.OUTPUT_DIR)


if __name__ == "__main__":
    main()
