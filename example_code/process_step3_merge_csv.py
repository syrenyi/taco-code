import os
import json
import pandas as pd
from pathlib import Path
import logging

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 全局路径和配置 ---
ROOT_DIR = Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / 'data'
CSV_BASE_DIR = DATA_DIR / 'csv'
OUTPUT_BASE_DIR = DATA_DIR / 'merged_output'
CONFIG_FILE = ROOT_DIR / 'config.json'
DEFAULT_CSV_SUBDIR = 'reports_tvm_net_none'


def load_config():
    """从 config.json 加载配置。"""
    logging.info(f"正在从 {CONFIG_FILE} 加载配置...")
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
        if 'max_workers' not in config or config['max_workers'] is None:
            config['max_workers'] = os.cpu_count() or 4
        return config
    except FileNotFoundError:
        logging.error(f"错误: 配置文件 {CONFIG_FILE} 未找到。")
        exit(1)
    except json.JSONDecodeError:
        logging.error(f"错误: 配置文件 {CONFIG_FILE} 格式不正确。")
        exit(1)


def setup_directories():
    """确保输出基础目录存在。"""
    logging.info(f"正在检查并创建合并输出基础目录: {OUTPUT_BASE_DIR}")
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    logging.info("合并输出基础目录已准备就绪。")


def _normalize_directory_list(raw_value):
    """将配置中的目录值规范化为列表。"""
    if raw_value is None:
        return [DEFAULT_CSV_SUBDIR]
    if isinstance(raw_value, str):
        return [raw_value]
    try:
        values = list(raw_value)
        return values or [DEFAULT_CSV_SUBDIR]
    except TypeError:
        return [DEFAULT_CSV_SUBDIR]


def _resolve_csv_directories(config):
    """基于配置计算需要处理的 CSV 目录。"""
    directories = []
    for entry in _normalize_directory_list(config.get("csv_directories")):
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = CSV_BASE_DIR / entry
        directories.append(candidate)
    return directories


def _relative_to_base(path, base_dir):
    """返回 path 相对 base_dir 的子路径，无法计算时退回文件夹名。"""
    try:
        relative = path.relative_to(base_dir)
        return relative if str(relative) else Path('.')
    except ValueError:
        return Path(path.name)

# --- 网络模型识别 ---
NETWORK_IDENTIFIER_MAP = {
    "mobilenet": "mobilenet",
    "resnet18": "resnet18",
    "resnet34": "resnet34",
    "resnet50": "resnet50",
    "squeezenet": "squeezenet",
    "vgg11": "vgg11",
    "vgg16": "vgg16",
    "vgg19": "vgg19",
    "alexnet": "alexnet",
    "googlenet": "googlenet",
    "shufflenet": "shufflenet",
}

# --- 用户配置 ---
# (3) 我们感兴趣的 metricId 列表
INTERESTED_METRIC_IDS = [0, 1]
# (2) 我们感兴趣的 NVTX 事件名称中包含的子字符串
NVTX_FILTER_SUBSTRING = '_main_loop_'


def detect_network_from_prefix(prefix: str):
    """根据文件前缀判断是否属于指定网络模型。"""
    lowered = (prefix or '').lower()
    for key, canonical in NETWORK_IDENTIFIER_MAP.items():
        if key in lowered:
            return canonical
    return None


def _nvtx_patterns_for_prefix(prefix: str):
    """
    根据文件前缀推断需要优先匹配的 NVTX 文本模式。
    优先顺序：
      - conv2d_main_tensorrt / linear_main_tensorrt / pooling_main_tensorrt
      - 回退到全局的 NVTX_FILTER_SUBSTRING（默认 '_main_loop_'）
    """
    fname = (prefix or '').lower()
    patterns = []

    network_name = detect_network_from_prefix(prefix)
    if network_name:
        # TensorRT 网络的 NVTX 标记为 {network}_trt_run_{idx} (idx: 0-99)，需要保留全部事件
        patterns.extend([
            f"{network_name}_tvm_run_",
            f"{network_name}_trt_run_",
            f"{network_name}_run_",  # 兼容 PyTorch/其他命名
        ])

    # 针对 conv2d/linear/pooling 的特殊事件名（TensorRT）
    if 'conv2d' in fname or 'conv_' in fname or 'conv' in fname:
        patterns.insert(0, 'conv2d_main_tensorrt')
    if 'linear' in fname or 'fc' in fname or 'fullyconnected' in fname:
        patterns.insert(0, 'linear_main_tensorrt')
    if 'pool' in fname or 'pooling' in fname:
        patterns.insert(0, 'pooling_main_tensorrt')

    patterns.append(NVTX_FILTER_SUBSTRING)

    # 去重，保持顺序
    seen = set()
    ordered = []
    for p in patterns:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered


def process_experiment_files(prefix, soc_path, nvtx_path, target_path, output_dir):
    """
    加载、筛选、处理并合并单个实验的三个CSV文件。
    """
    try:
        logging.info(f"--- 开始处理实验: {prefix} ---")
        
        # 1. 加载所有需要的CSV文件
        logging.info("步骤 1/5: 加载CSV文件...")
        soc_metrics_df = pd.read_csv(soc_path)
        nvtx_events_df = pd.read_csv(nvtx_path)
        target_info_df = pd.read_csv(target_path)
        
        # 2. 预筛选数据，减少后续处理量
        logging.info(f"步骤 2/5: 预筛选 Metric ID 和 NVTX 事件...")
        
        # (3) 筛选感兴趣的 metricId
        soc_metrics_df = soc_metrics_df[soc_metrics_df['metricId'].isin(INTERESTED_METRIC_IDS)].copy()
        if soc_metrics_df.empty:
            logging.warning(f"在 {soc_path.name} 中未找到任何感兴趣的 Metric ID ({INTERESTED_METRIC_IDS})，跳过此实验。")
            return

        # (2) 筛选感兴趣的 NVTX 事件（支持特殊事件名并带回退）
        chosen_pattern = None
        patterns = _nvtx_patterns_for_prefix(prefix)
        for pattern in patterns:
            filtered = nvtx_events_df[nvtx_events_df['text'].str.contains(pattern, na=False)].copy()
            if not filtered.empty:
                nvtx_events_df = filtered
                chosen_pattern = pattern
                logging.info(f"  -> NVTX 模式 '{pattern}' 匹配到 {len(nvtx_events_df)} 条事件。")
                break
        if nvtx_events_df.empty:
            logging.warning(
                f"在 {nvtx_path.name} 中未找到任何匹配的 NVTX 事件（尝试了: {patterns}），跳过此实验。"
            )
            return
            
        logging.info(f"  -> Metric 数据筛选后剩余 {len(soc_metrics_df)} 行。")
        logging.info(f"  -> NVTX 事件筛选后剩余 {len(nvtx_events_df)} 个相关事件。")

        # 3. 关联 metricName
        logging.info(f"步骤 3/5: 关联 Metric 名称...")
        metric_names_df = target_info_df[['metricId', 'metricName']].drop_duplicates()
        merged_df = pd.merge(soc_metrics_df, metric_names_df, on='metricId', how='left')

        # 4. 高效地关联 nvtxName 并过滤
        logging.info("步骤 4/5: 关联 NVTX 事件并过滤时间戳...")
        
        # 确保时间戳列是数字类型以便进行比较
        merged_df['rawTimestamp'] = pd.to_numeric(merged_df['rawTimestamp'])
        nvtx_events_df['start'] = pd.to_numeric(nvtx_events_df['start'])
        nvtx_events_df['end'] = pd.to_numeric(nvtx_events_df['end'])
        
        # 使用 pandas 的 IntervalIndex 进行高效的区间查找
        nvtx_events_df = nvtx_events_df.sort_values('start')
        intervals = pd.IntervalIndex.from_arrays(
            nvtx_events_df['start'], 
            nvtx_events_df['end'], 
            closed='both' # 区间包含左右端点
        )
        
        # 找到每个时间戳所在的区间的索引 (-1 表示未找到)
        locations = intervals.get_indexer(merged_df['rawTimestamp'])
        
        # 只保留那些成功找到匹配区间的数据行 (locations != -1)
        merged_df = merged_df[locations != -1].copy()
        valid_locations = locations[locations != -1]
        
        if merged_df.empty:
            logging.warning("没有 SOC metric 时间戳落在任何相关的 NVTX 事件区间内，无数据可保存。")
            return
            
        # 为保留下的行添加 nvtxName
        # .values 可以避免 pandas 潜在的索引对齐问题
        merged_df['nvtxName'] = nvtx_events_df['text'].iloc[valid_locations].values
        
        # 5. 格式化并保存最终结果
        logging.info("步骤 5/5: 格式化并保存最终文件...")
        # 重命名 'rawTimestamp' -> 'timestamp'
        merged_df.rename(columns={'rawTimestamp': 'timestamp'}, inplace=True)
        
        # (1) 选择并重排我们需要的列
        final_columns = ['timestamp', 'metricId', 'metricName', 'value', 'nvtxName']
        final_df = merged_df[final_columns]
        
        output_filename = output_dir / f"{prefix}_merged_final.csv"
        final_df.to_csv(output_filename, index=False)
        logging.info(f" 成功创建文件: {output_filename}，包含 {len(final_df)} 行数据。")

    except FileNotFoundError as e:
        logging.error(f"处理实验 {prefix} 时文件未找到: {e}")
    except Exception as e:
        logging.error(f"处理实验 {prefix} 时发生未知错误: {e}", exc_info=True)


def process_csv_directory(csv_dir: Path, output_dir: Path):
    """处理单个 CSV 目录以生成对应的合并输出。"""
    logging.info(f"--- 开始处理 CSV 目录: {csv_dir} -> {output_dir} ---")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_soc_files = csv_dir.glob('*_SOC_METRICS.csv')
    soc_metric_files = [
        f for f in all_soc_files
        if "_TARGET_INFO" not in f.name
    ]

    if not soc_metric_files:
        logging.error(f"在目录 {csv_dir} 中没有找到任何规范命名的基准 '*_SOC_METRICS.csv' 文件。")
        return

    logging.info(f"在目录 {csv_dir} 中发现 {len(soc_metric_files)} 个实验需要处理。")

    for soc_path in soc_metric_files:
        prefix = soc_path.name.removesuffix('_SOC_METRICS.csv').strip()

        nvtx_path = csv_dir / f"{prefix}_NVTX_EVENTS.csv"
        target_path = csv_dir / f"{prefix}_TARGET_INFO_SOC_METRICS.csv"

        if not nvtx_path.exists() or not target_path.exists():
            logging.warning(
                f"实验 '{prefix}' (目录: {csv_dir}) 缺少必要的CSV文件 (NVTX_EVENTS 或 TARGET_INFO)，跳过处理。"
            )
            continue

        process_experiment_files(prefix, soc_path, nvtx_path, target_path, output_dir)

    logging.info(f"--- 目录 {csv_dir} 的合并任务已完成 ---")


def main():
    """主函数，查找所有实验的CSV文件并启动合并流程。"""
    logging.info("========================================")
    logging.info("=     开始合并和处理性能分析 CSV 文件     =")
    logging.info("========================================")

    config = load_config()
    setup_directories()
    csv_dirs = _resolve_csv_directories(config)

    processed_any = False
    for csv_dir in csv_dirs:
        if not csv_dir.exists():
            logging.warning(f"目录 {csv_dir} 不存在，跳过。")
            continue

        relative_subdir = _relative_to_base(csv_dir, CSV_BASE_DIR)
        output_dir = OUTPUT_BASE_DIR / relative_subdir
        process_csv_directory(csv_dir, output_dir)
        processed_any = True

    if not processed_any:
        logging.warning("未处理任何 CSV 目录，请检查配置。")

    logging.info("========================================")
    logging.info("=            所有合并任务已完成            =")
    logging.info("========================================")


if __name__ == "__main__":
    main()