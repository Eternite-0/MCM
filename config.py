# -*- coding: utf-8 -*-
"""
全局配置文件。

使用方法：
1. sample 模式：把样本 zip、清单 csv、数据集3/4 xlsx 放到 project/data 目录；
2. full 模式：修改下面 DATASET1_FULL_DIR、DATASET2_FULL_DIR、DATASET3_XLSX、DATASET4_XLSX；
3. 也可通过环境变量覆盖，例如：SET DATASET1_FULL_DIR=D:\\xxx\\数据集1...
"""
import os
from pathlib import Path

# =========================
# 0. 基础目录
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = PROJECT_ROOT / "logs"
CACHE_DIR = PROJECT_ROOT / "cache"

# 在 ChatGPT 沙盒测试时，附件通常位于 /mnt/data；本地 Windows 不会依赖这个目录。
EXTRA_INPUT_DIRS = [PROJECT_ROOT.parent, Path("/mnt/data")]

# =========================
# 1. 运行模式与数据路径
# =========================
RUN_MODE_DEFAULT = "sample"  # sample 或 full

# 本地完整数据路径：请按需修改。
DATASET1_FULL_DIR = r"D:\LNU 项目\2026数学建模\数维杯\2026年第十一届数维杯大学生数学建模挑战赛（春季赛）赛题(1)\B题\数据集\数据集1：历史真实文件数据"
DATASET2_FULL_DIR = r"D:\LNU 项目\2026数学建模\数维杯\2026年第十一届数维杯大学生数学建模挑战赛（春季赛）赛题(1)\B题\数据集\数据集2：后续流入的半结构化记录数据"
DATASET3_XLSX = r"D:\LNU 项目\2026数学建模\数维杯\2026年第十一届数维杯大学生数学建模挑战赛（春季赛）赛题(1)\B题\数据集\数据集3：后续流入的匿名原始文件数据.xlsx"
DATASET4_XLSX = r"D:\LNU 项目\2026数学建模\数维杯\2026年第十一届数维杯大学生数学建模挑战赛（春季赛）赛题(1)\B题\数据集\数据集4：业务规则与资源约束表.xlsx"

# 环境变量覆盖：适用于 Linux 沙箱、CI 等需要不同路径的场景。
if os.environ.get("DATASET1_FULL_DIR"):
    DATASET1_FULL_DIR = os.environ["DATASET1_FULL_DIR"]
if os.environ.get("DATASET2_FULL_DIR"):
    DATASET2_FULL_DIR = os.environ["DATASET2_FULL_DIR"]
if os.environ.get("DATASET3_XLSX"):
    DATASET3_XLSX = os.environ["DATASET3_XLSX"]
if os.environ.get("DATASET4_XLSX"):
    DATASET4_XLSX = os.environ["DATASET4_XLSX"]
if os.environ.get("RUN_MODE_DEFAULT"):
    RUN_MODE_DEFAULT = os.environ["RUN_MODE_DEFAULT"]
if os.environ.get("ALLOW_MODEL_DOWNLOAD"):
    ALLOW_MODEL_DOWNLOAD = os.environ["ALLOW_MODEL_DOWNLOAD"].lower() in ("1", "true", "yes")

# sample 模式默认文件名。建议把附件复制到 project/data 目录。
SAMPLE_DATASET1_ZIP = DATA_DIR / "sample_dataset1.zip"
SAMPLE_DATASET2_ZIP = DATA_DIR / "sample_dataset2.zip"
SAMPLE_DATASET1_DIR = DATA_DIR / "sample_dataset1"
SAMPLE_DATASET2_DIR = DATA_DIR / "sample_dataset2"

DATASET1_MANIFEST = DATA_DIR / "dataset1_manifest.csv"
DATASET2_MANIFEST = DATA_DIR / "dataset2_manifest.csv"
DATASET1_SAMPLE_MANIFEST = DATA_DIR / "dataset1_sample_manifest.csv"
DATASET2_SAMPLE_MANIFEST = DATA_DIR / "dataset2_sample_manifest.csv"
DATASET3_SAMPLE_XLSX = DATA_DIR / "数据集3：后续流入的匿名原始文件数据.xlsx"
DATASET4_SAMPLE_XLSX = DATA_DIR / "数据集4：业务规则与资源约束表.xlsx"

# 支持的真实文件类型。
SUPPORTED_EXTS = {".txt", ".docx", ".pdf", ".xlsx", ".xls", ".jpg", ".jpeg", ".png"}

# =========================
# 2. 文本抽取与缓存参数
# =========================
TEXT_ENCODINGS = ["utf-8-sig", "utf-8", "gbk", "gb18030", "big5"]
MAX_EXCEL_ROWS_PER_SHEET = 2000   # Excel 单 sheet 最多抽取行数；防止超大表格过慢
MAX_EXCEL_COLS_PER_SHEET = 120
MAX_PDF_PAGES = 300               # 0 或 None 表示不限页
SAMPLE_DATASET3_MAX_ROWS = 200       # sample 模式下数据集3最多读取行数；0 表示不限
OUTPUT_TEXT_MAX_CHARS = 30000     # 输出 CSV/Excel 中文本最大长度；完整文本保存在 cache
MODEL_TEXT_MAX_CHARS = 60000      # 进入向量化模型的最大文本长度
ENABLE_IMAGE_OCR = True          # 无 OCR 环境时建议 False；图片会标记 need_ocr=True
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"                # 如 r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

# =========================
# 3. 特征工程参数
# =========================
FEATURE_PREPROCESSING_VERSION = "2026-05-08-ocr-structure-composite-v6"
MIN_TOKEN_LEN = 2
TFIDF_MAX_FEATURES = 12000
MAX_TOKENS_PER_DOC = 2500
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 1
TFIDF_MAX_DF = 0.95
TFIDF_SVD_DIM = 128
TFIDF_FIT_CORPUS = "all"  # all 使用全量无标签语料拟合词表，history 仅使用历史集。
TFIDF_REDUCER = "svd"     # svd 优先 LSA 语义降维；失败时自动退化为 random_projection。
RANDOM_STATE = 42

# OCR/工程噪声过滤。历史图片 OCR 中常出现 aT、tt、Re、Siu 等短拉丁乱码；
# 另外 truncate_text 的截断说明、Excel/PDF 元信息、网页 URL 片段也不能进入语义特征。
DROP_SHORT_LATIN_TOKENS = True
SHORT_LATIN_MAX_LEN = 3
DROP_PURE_LATIN_TOKENS = False
LATIN_TOKEN_ALLOWLIST = {"gdp", "cpi", "ppi", "rmb", "ai"}
DROP_STANDALONE_DECIMAL_NUMBERS = True
KEEP_YEAR_NUMBER_TOKENS = True
MERGE_SPACED_CHINESE_OCR = True
TEXT_VECTOR_WEIGHT = 0.85
METADATA_VECTOR_WEIGHT = 0.25
MODEL_ARTIFACT_TOKENS = {
    "truncated", "chars", "unnamed", "sheet", "sheets", "rows", "cols", "column", "columns",
    "page", "pages", "nan", "none", "null",
}
URL_META_TOKENS = {
    "http", "https", "www", "html", "htm", "jpg", "jpeg", "png", "gif", "cn", "com", "gov",
    "stats", "ndsj", "sj", "pdf", "doc", "docx", "xls", "xlsx", "txt",
}
MODEL_METADATA_PHRASES = {
    "图片名称", "图片编号", "下载时间", "下载地址", "下载链接", "下载url", "下载URL",
    "图片", "图像", "编号", "名称", "下载",
}

# 语义向量：优先 sentence-transformers，失败自动回退到 TF-IDF/SVD。
USE_SENTENCE_TRANSFORMER = True
ALLOW_MODEL_DOWNLOAD = False  # 比赛复现实验建议 False；已有本地缓存时可加载
ST_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # 可改为中文模型，如 shibing624/text2vec-base-chinese
ST_BATCH_SIZE = 32

# 中文停用词和常见无意义词，工程运行时可自行扩充。
STOPWORDS = {
    "的", "了", "和", "与", "及", "或", "在", "对", "为", "以", "是", "有", "中", "等", "将", "并", "及其",
    "进行", "开展", "工作", "相关", "情况", "根据", "关于", "通知", "要求", "管理", "文件", "材料", "附件",
    "单位", "部门", "项目", "数据", "内容", "信息", "我们", "你们", "他们", "通过", "进一步", "有关", "本", "该",
    "年", "月", "日", "第一", "第二", "第三", "以及", "形成", "主要", "需要", "使用", "如下", "包括", "其中"
}

# 业务关键词：用于可解释特征、主题命名和复核优先级。
BUSINESS_KEYWORDS = {
    "统计年鉴": ["统计", "年鉴", "指标", "地区", "人口", "生产总值", "指数", "居民", "企业", "行业", "投资", "收入", "支出", "就业", "价格", "总值"],
    "图片元数据": ["图片", "图像", "编号", "名称", "下载", "链接", "网页", "目录", "索引"],
    "资金财务": ["资金", "财政", "经费", "预算", "拨款", "补贴", "补助", "资助", "奖补", "基金", "金额", "万元", "元", "支付", "结算", "费用", "成本", "收入", "支出", "金融"],
    "科技科研": ["科技", "科研", "研究", "创新", "实验", "课题", "成果", "专利", "技术", "平台", "高新", "研发", "攻关", "科学"],
    "教育培训": ["教育", "培训", "课程", "学生", "教学", "学科", "竞赛", "毕业", "论文", "人才", "教师", "学校", "大学", "继续教育"],
    "行政通知": ["通知", "公示", "公告", "方案", "办法", "细则", "意见", "会议", "报送", "申报", "审批", "备案", "目录", "名单"],
    "组织人事": ["人事", "岗位", "招聘", "考核", "聘任", "干部", "人员", "绩效", "职称", "任职", "组织"],
    "能源环保": ["能源", "绿色", "低碳", "环保", "生态", "碳", "减排", "水电", "风电", "太阳能", "气候", "环境"],
    "法务制度": ["合同", "协议", "法律", "法规", "制度", "责任", "条款", "合规", "监督", "审计", "风险"],
    "建设采购": ["采购", "招标", "投标", "工程", "建设", "设备", "供应商", "验收", "施工", "资产"]
}

THEME_RULES = {
    "统计指标与年鉴表格": BUSINESS_KEYWORDS["统计年鉴"],
    "图片索引与下载元数据": BUSINESS_KEYWORDS["图片元数据"],
    "资金扶持与财务管理": BUSINESS_KEYWORDS["资金财务"],
    "科技项目与科研创新": BUSINESS_KEYWORDS["科技科研"],
    "教育培训与人才培养": BUSINESS_KEYWORDS["教育培训"],
    "行政通知与制度安排": BUSINESS_KEYWORDS["行政通知"],
    "组织人事与绩效管理": BUSINESS_KEYWORDS["组织人事"],
    "能源环保与绿色发展": BUSINESS_KEYWORDS["能源环保"],
    "法务合规与制度治理": BUSINESS_KEYWORDS["法务制度"],
    "采购建设与资产管理": BUSINESS_KEYWORDS["建设采购"],
}

# =========================
# 4. 问题一：聚类参数
# =========================
Q1_FIXED_K = 4  # 论文分类体系按四类归纳；设为 None 可恢复网格搜索。
Q1_MANUAL_CATEGORY_NAMES = {
    0: "科研论文与模型方法材料",
    1: "综合统计指标与行业分类资料",
    2: "机构设施与基本情况统计",
    3: "区域民生与公共服务统计",
}
Q1_MANUAL_CATEGORY_NOTES = {
    0: "代表文件集中于学位论文、教学评估、数学建模、矩阵函数和算法模型等科研论文或方法类材料。",
    1: "代表文件集中于主要指标解释、行业划分、价格指数、工业生产、居民消费和综合统计分类资料。",
    2: "代表文件集中于农场、河流、邮电、高速铁路、律师公证调解等机构设施或业务基本情况统计表。",
    3: "代表文件集中于分地区教育、地震、气象、水利、货运、居民收入和社会保险等区域民生公共服务统计表。",
}
K_RANGE = list(range(4, 13))
KMEANS_N_INIT = 5
KMEANS_MAX_ITER = 120
MIN_TEXT_LENGTH_FOR_CLUSTER = 5
TOP_KEYWORDS_PER_DOC = 12
TOP_KEYWORDS_PER_CATEGORY = 18
REPRESENTATIVE_FILES_PER_CATEGORY = 8

# =========================
# 5. 问题二：归类阈值
# =========================
Q2_METHOD = "hybrid_center_knn_keyword"
Q2_KNN_TOPK = 5
Q2_SCORE_WEIGHTS = {
    "center": 0.45,
    "neighbor": 0.40,
    "keyword": 0.15,
}
CLEAR_TOP1_SIM_THRESHOLD = 0.45
CLEAR_MARGIN_THRESHOLD = 0.08
MULTI_TOP1_SIM_THRESHOLD = 0.32
MULTI_MARGIN_THRESHOLD = 0.08
UNABLE_TOP1_SIM_THRESHOLD = 0.28
LOW_CONFIDENCE_REVIEW_THRESHOLD = 0.45

# =========================
# 6. 问题三：复核优先级与资源约束
# =========================
PRIORITY_WEIGHTS = {
    "urgency": 0.30,
    "misclassification_risk": 0.40,
    "review_necessity": 0.30,
}
PRIORITY_LEVEL_THRESHOLDS = {
    "high": 0.75,
    "medium": 0.50,
}
NEED_REVIEW_PRIORITY_THRESHOLD = 0.58
REVIEW_HOURLY_COST = 80.0
REFERENCE_DATE = "2026-05-08"  # 为保证复现，统一设定参考日期；可改为比赛当天或实际运行日

URGENCY_KEYWORDS = ["紧急", "立即", "限时", "截止", "期限", "尽快", "报送", "申报", "公示", "通知", "会议", "当天", "本周", "近期", "时效", "到期"]
FUND_KEYWORDS = BUSINESS_KEYWORDS["资金财务"]
HIGH_RISK_KEYWORDS = ["资金", "财政", "经费", "预算", "合规", "审计", "风险", "责任", "合同", "法律", "审批", "公示", "名单", "资助", "补贴"]

# 审核时间估计，单位：分钟。
BASE_REVIEW_MINUTES = 8
REVIEW_MINUTES_BY_EXT = {
    ".txt": 6,
    ".record": 5,
    ".docx": 10,
    ".pdf": 12,
    ".xlsx": 14,
    ".xls": 14,
    ".jpg": 8,
    ".jpeg": 8,
    ".png": 8,
}
MAX_REVIEW_MINUTES = 45

# =========================
# 7. 输出文件名
# =========================
FILE_INDEX_CSV = OUTPUT_DIR / "file_index.csv"
FEATURES_CSV = OUTPUT_DIR / "features.csv"
DOCUMENT_VECTORS_NPY = OUTPUT_DIR / "document_vectors.npy"
Q1_CLASSIFICATION_XLSX = OUTPUT_DIR / "q1_dataset1_classification.xlsx"
Q1_CATEGORY_SUMMARY_XLSX = OUTPUT_DIR / "q1_category_summary.xlsx"
Q2_CLASSIFICATION_XLSX = OUTPUT_DIR / "q2_new_data_classification.xlsx"
Q2_EVALUATION_XLSX = OUTPUT_DIR / "q2_evaluation_metrics.xlsx"
Q3_REVIEW_PRIORITY_XLSX = OUTPUT_DIR / "q3_review_priority.xlsx"
Q3_SCENARIO_COMPARISON_XLSX = OUTPUT_DIR / "q3_scenario_comparison.xlsx"

# 中间模型文件。
EXTRACTION_CACHE_DIR = CACHE_DIR / "extracted_docs"
TFIDF_VECTORIZER_PATH = CACHE_DIR / "tfidf_vectorizer.joblib"
SVD_MODEL_PATH = CACHE_DIR / "svd_model.joblib"
VECTOR_META_PATH = CACHE_DIR / "vector_meta.json"
Q1_MODEL_PATH = CACHE_DIR / "q1_kmeans_model.joblib"
Q1_CATEGORY_CENTERS_PATH = CACHE_DIR / "q1_category_centers.npy"
Q1_CATEGORY_META_PATH = CACHE_DIR / "q1_category_meta.json"
