#!/usr/bin/env python3
"""步骤 3（拷贝自 参考代码/process_step3_merge_csv.py，仅改 NVTX 模式）。

改动：`_nvtx_patterns_for_prefix` 在优先级最高处加入本实验的
"{model}_{config}_run_" 模式（runner 的 NVTX 命名），其余逻辑
（metricId [0,1] 过滤、区间 join、输出 [timestamp, metricId,
metricName, value, nvtxName]）与参考版完全一致。
"""

import json
import logging
import os
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

ROOT_DIR = Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / 'data'
CSV_BASE_DIR = DATA_DIR / 'csv'
OUTPUT_BASE_DIR = DATA_DIR / 'merged_output'
CONFIG_FILE = ROOT_DIR / 'config.json'


def load_config():
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        config = json.load(f)
    if 'max_workers' not in config or config['max_workers'] is None:
        config['max_workers'] = os.cpu_count() or 4
    return config


def _normalize_directory_list(raw_value):
    if raw_value is None:
        return []
    if isinstance(raw_value, str):
        return [raw_value]
    return list(raw_value) or []


def _resolve_csv_directories(config):
    directories = []
    for entry in _normalize_directory_list(config.get("csv_directories")):
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = CSV_BASE_DIR / entry
        directories.append(candidate)
    return directories


def _relative_to_base(path, base_dir):
    try:
        relative = path.relative_to(base_dir)
        return relative if str(relative) else Path('.')
    except ValueError:
        return Path(path.name)


# --- 网络模型识别（与参考版一致） ---
NETWORK_IDENTIFIER_MAP = {
    "mobilenet_v2": "mobilenet_v2",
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

INTERESTED_METRIC_IDS = [0, 1, 2, 3]   # 0/1=DRAM 总量, 2/3=CPU 来源（可缺省）
NVTX_FILTER_SUBSTRING = '_main_loop_'

# --- 本实验新增：消融档位标签（configs.py 的 CONFIG_LABELS 副本） ---
ABLATION_CONFIG_LABELS = [
    "pytorch", "tvmfull", "tvmnofusion", "tvmnotiling",
    "tvmnocache", "tvmnoinline", "tvmnopvu", "tvmnokernelsel",
]


def detect_network_from_prefix(prefix: str):
    """返回 (canonical, 命中的原始 key)；key 用于拼 NVTX 模式。"""
    lowered = (prefix or '').lower()
    for key, canonical in NETWORK_IDENTIFIER_MAP.items():
        if key in lowered:
            return canonical, key
    return None, None


def _nvtx_patterns_for_prefix(prefix: str):
    _, key = detect_network_from_prefix(prefix)
    patterns = []
    if key:
        # 本实验的 runner 标记：{model}_{config}_run_{i}
        patterns.extend(f"{key}_{cfg}_run_"
                        for cfg in ABLATION_CONFIG_LABELS)
        # 参考版原有模式（兼容既有数据）
        patterns.extend([
            f"{key}_tvm_run_",
            f"{key}_trt_run_",
            f"{key}_run_",
        ])
    patterns.append(NVTX_FILTER_SUBSTRING)

    seen = set()
    ordered = []
    for p in patterns:
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered


def process_experiment_files(prefix, soc_path, nvtx_path, target_path, output_dir):
    try:
        logging.info(f"--- 开始处理实验: {prefix} ---")
        soc_metrics_df = pd.read_csv(soc_path)
        nvtx_events_df = pd.read_csv(nvtx_path)
        target_info_df = pd.read_csv(target_path)

        soc_metrics_df = soc_metrics_df[
            soc_metrics_df['metricId'].isin(INTERESTED_METRIC_IDS)].copy()
        if soc_metrics_df.empty:
            logging.warning(
                f"在 {soc_path.name} 中未找到 metricId {INTERESTED_METRIC_IDS}，跳过。")
            return

        chosen_pattern = None
        patterns = _nvtx_patterns_for_prefix(prefix)
        for pattern in patterns:
            filtered = nvtx_events_df[
                nvtx_events_df['text'].str.contains(pattern, na=False)].copy()
            if not filtered.empty:
                nvtx_events_df = filtered
                chosen_pattern = pattern
                logging.info(f"  -> NVTX 模式 '{pattern}' 匹配到 {len(nvtx_events_df)} 条事件。")
                break
        if chosen_pattern is None:
            logging.warning(
                f"在 {nvtx_path.name} 中未找到任何匹配的 NVTX 事件"
                f"（尝试了: {patterns}），跳过此实验。")
            return

        logging.info(f"  -> Metric 数据筛选后剩余 {len(soc_metrics_df)} 行。")

        metric_names_df = target_info_df[['metricId', 'metricName']].drop_duplicates()
        merged_df = pd.merge(soc_metrics_df, metric_names_df, on='metricId', how='left')

        merged_df['rawTimestamp'] = pd.to_numeric(merged_df['rawTimestamp'])
        nvtx_events_df['start'] = pd.to_numeric(nvtx_events_df['start'])
        nvtx_events_df['end'] = pd.to_numeric(nvtx_events_df['end'])

        nvtx_events_df = nvtx_events_df.sort_values('start')
        intervals = pd.IntervalIndex.from_arrays(
            nvtx_events_df['start'], nvtx_events_df['end'], closed='both')

        locations = intervals.get_indexer(merged_df['rawTimestamp'])
        merged_df = merged_df[locations != -1].copy()
        valid_locations = locations[locations != -1]

        if merged_df.empty:
            logging.warning("没有 SOC metric 时间戳落在任何相关的 NVTX 事件区间内。")
            return

        merged_df['nvtxName'] = nvtx_events_df['text'].iloc[valid_locations].values

        merged_df.rename(columns={'rawTimestamp': 'timestamp'}, inplace=True)
        final_df = merged_df[['timestamp', 'metricId', 'metricName', 'value', 'nvtxName']]

        output_filename = output_dir / f"{prefix}_merged_final.csv"
        final_df.to_csv(output_filename, index=False)
        logging.info(f" 成功创建文件: {output_filename}，包含 {len(final_df)} 行数据。")

    except FileNotFoundError as e:
        logging.error(f"处理实验 {prefix} 时文件未找到: {e}")
    except Exception as e:  # noqa: BLE001
        logging.error(f"处理实验 {prefix} 时发生未知错误: {e}", exc_info=True)


def process_csv_directory(csv_dir: Path, output_dir: Path):
    logging.info(f"--- 开始处理 CSV 目录: {csv_dir} -> {output_dir} ---")
    output_dir.mkdir(parents=True, exist_ok=True)

    soc_metric_files = [
        f for f in csv_dir.glob('*_SOC_METRICS.csv')
        if "_TARGET_INFO" not in f.name
    ]
    if not soc_metric_files:
        logging.error(f"在目录 {csv_dir} 中没有 '*_SOC_METRICS.csv' 文件。")
        return

    logging.info(f"在目录 {csv_dir} 中发现 {len(soc_metric_files)} 个实验。")
    for soc_path in soc_metric_files:
        prefix = soc_path.name.removesuffix('_SOC_METRICS.csv').strip()
        nvtx_path = csv_dir / f"{prefix}_NVTX_EVENTS.csv"
        target_path = csv_dir / f"{prefix}_TARGET_INFO_SOC_METRICS.csv"
        if not nvtx_path.exists() or not target_path.exists():
            logging.warning(f"实验 '{prefix}' 缺少 NVTX_EVENTS 或 TARGET_INFO，跳过。")
            continue
        process_experiment_files(prefix, soc_path, nvtx_path, target_path, output_dir)


def main():
    logging.info("= 步骤3: 合并 CSV（参考版 + 消融 NVTX 模式） =")
    config = load_config()
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    processed = False
    for csv_dir in _resolve_csv_directories(config):
        if not csv_dir.exists():
            logging.warning(f"目录 {csv_dir} 不存在，跳过。")
            continue
        rel = _relative_to_base(csv_dir, CSV_BASE_DIR)
        process_csv_directory(csv_dir, OUTPUT_BASE_DIR / rel)
        processed = True
    if not processed:
        logging.warning("未处理任何 CSV 目录。")
    logging.info("= 步骤3 完成 =")


if __name__ == '__main__':
    main()
