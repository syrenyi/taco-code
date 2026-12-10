import argparse
import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# contention 实验适配版：输入为本机 probe 采集的 {network}_probe_trace.csv
# （collect_pytorch_trace.py 产出，单一带宽流，无 read/write 双通道），
# 标签取自 contention/output/labels/{Network}_layer.txt。

ROOT_DIR = Path(__file__).parent.resolve()
DEFAULT_INPUT_DIR = ROOT_DIR / 'output' / 'pytorch_trace'
DEFAULT_LABEL_DIR = ROOT_DIR / 'output' / 'labels'
DEFAULT_DATASET_DIR = ROOT_DIR / 'output' / 'sca_dataset' / 'pytorch'
# probe trace 的轮命名：{network}_run_{idx}
RUN_PATTERN = re.compile(r'(?P<network>.+?)_run_(?P<idx>\d+)$')
CSV_GLOB = '*_probe_trace.csv'
REQUIRED_COLUMNS = {'timestamp_us', 'bandwidth_gbps', 'run_name'}
DATASET_SPLITS = (
    ('train', 0.7),
    ('val', 0.2),
    ('test', 0.1),
)
RunEntry = Tuple[int, np.ndarray, str]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert per-model probe trace CSVs into per-run numpy tensors for SCA training.'
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help='Directory containing *_probe_trace.csv files (default: %(default)s).'
    )
    parser.add_argument(
        '--dataset-dir',
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help='Root directory for split dataset outputs (default: %(default)s).'
    )
    parser.add_argument(
        '--label-dir',
        type=Path,
        default=DEFAULT_LABEL_DIR,
        help='Directory containing canonical {Network}_layer.txt label templates (default: %(default)s).'
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Recreate npy files even if they already exist.'
    )
    return parser.parse_args()


def ensure_columns_present(df: pd.DataFrame, required_cols):
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {missing}')


def load_label_sequences(label_dir: Path) -> Dict[str, str]:
    if not label_dir.exists():
        raise FileNotFoundError(f'标签目录不存在: {label_dir}')

    label_map: Dict[str, str] = {}
    for label_file in label_dir.glob('*_layer.txt'):
        network_name = label_file.stem
        if network_name.endswith('_layer'):
            network_name = network_name[:-6]
        content = label_file.read_text(encoding='utf-8').strip()
        if not content:
            logging.warning('%s 为空，跳过该标签模板。', label_file.name)
            continue
        label_map[network_name.lower()] = content

    if not label_map:
        raise ValueError(f'在 {label_dir} 中未找到任何有效的标签模板。')
    return label_map


def convert_group_to_array(group: pd.DataFrame, run_name: str) -> np.ndarray:
    subset = group[['timestamp_us', 'bandwidth_gbps']].sort_values('timestamp_us')

    if subset.empty:
        logging.warning("%s 没有任何带宽样本。", run_name)
        return None

    data = subset['bandwidth_gbps'].to_numpy(dtype=np.float32, copy=False)
    # shape -> (1, time_length)，保留通道维便于下游模型输入
    return data.reshape(1, -1)


def save_run_artifact_for_split(
    dataset_dir: Path,
    split: str,
    network: str,
    idx: int,
    array: np.ndarray,
    label_text: str,
    overwrite: bool,
) -> bool:
    split_root = dataset_dir / split
    npy_dir = split_root / 'npy'
    txt_dir = split_root / 'txt'
    npy_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    npy_path = npy_dir / f"{network}_run_{idx}.npy"
    txt_path = txt_dir / f"{network}_run_{idx}.txt"

    wrote_any = False

    if npy_path.exists() and not overwrite:
        logging.info("跳过 %s（已存在且未指定 --overwrite）。", npy_path.relative_to(dataset_dir))
    else:
        np.save(npy_path, array)
        wrote_any = True
        logging.info("写出 %s，形状为 %s。", npy_path.relative_to(dataset_dir), array.shape)

    if txt_path.exists() and not overwrite:
        logging.info("跳过 %s（已存在且未指定 --overwrite）。", txt_path.relative_to(dataset_dir))
    else:
        txt_path.write_text(label_text.strip() + '\n', encoding='utf-8')
        wrote_any = True
        logging.info("写出 %s，记录 layer sequence。", txt_path.relative_to(dataset_dir))

    return wrote_any


def process_csv_file(
    csv_path: Path,
    label_map: Dict[str, str],
    run_storage: Dict[str, List[RunEntry]],
) -> int:
    logging.info("处理文件 %s", csv_path.name)
    df = pd.read_csv(csv_path)
    ensure_columns_present(df, REQUIRED_COLUMNS)

    collected = 0
    for run_name, group in df.groupby('run_name'):
        match = RUN_PATTERN.match(str(run_name).strip())
        if not match:
            logging.warning(
                "run 名称 %s 不符合 {network}_run_{idx} 模式，已跳过。",
                run_name,
            )
            continue

        network = match.group('network')
        idx = int(match.group('idx'))
        label_key = network.lower()
        label_text = label_map.get(label_key)
        if label_text is None:
            logging.warning("未找到网络 %s 的 layer sequence 标签，跳过该片段。", network)
            continue

        array = convert_group_to_array(group, run_name)
        if array is None:
            continue

        run_storage.setdefault(network, []).append((idx, array, label_text))
        collected += 1

    logging.info("%s 处理完成，收集到 %d 个片段。", csv_path.name, collected)
    return collected


def _compute_split_counts(total: int) -> List[int]:
    if total == 0:
        return [0] * len(DATASET_SPLITS)
    raw = [total * ratio for _, ratio in DATASET_SPLITS]
    floors = [math.floor(x) for x in raw]
    remainder = total - sum(floors)
    remainders = [r - f for r, f in zip(raw, floors)]
    order = sorted(range(len(DATASET_SPLITS)), key=lambda i: remainders[i], reverse=True)
    idx = 0
    while remainder > 0:
        target = order[idx % len(order)]
        floors[target] += 1
        remainder -= 1
        idx += 1
    return floors


def split_and_save_runs(
    dataset_dir: Path,
    run_storage: Dict[str, List[RunEntry]],
    overwrite: bool,
):
    if not run_storage:
        logging.warning("没有收集到任何片段，跳过划分。")
        return

    dataset_dir.mkdir(parents=True, exist_ok=True)
    for split_name, _ in DATASET_SPLITS:
        (dataset_dir / split_name / 'npy').mkdir(parents=True, exist_ok=True)
        (dataset_dir / split_name / 'txt').mkdir(parents=True, exist_ok=True)

    for network, entries in run_storage.items():
        entries.sort(key=lambda item: item[0])
        total = len(entries)
        counts = _compute_split_counts(total)
        counts_by_split = {name: count for (name, _), count in zip(DATASET_SPLITS, counts)}
        logging.info("网络 %s 共 %d 个样本，将按照 %s 划分。", network, total, counts_by_split)

        cursor = 0
        for (split_name, _), count in zip(DATASET_SPLITS, counts):
            if count == 0:
                continue
            subset = entries[cursor:cursor + count]
            cursor += count
            for idx, array, label_text in subset:
                save_run_artifact_for_split(
                    dataset_dir,
                    split_name,
                    network,
                    idx,
                    array,
                    label_text,
                    overwrite,
                )


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    if not args.input_dir.exists():
        raise FileNotFoundError(f'输入目录不存在: {args.input_dir}')

    csv_files = sorted(args.input_dir.glob(CSV_GLOB))
    if not csv_files:
        raise FileNotFoundError(f'在 {args.input_dir} 下没有找到 {CSV_GLOB} 文件。')

    label_map = load_label_sequences(args.label_dir)

    total = 0
    run_storage: Dict[str, List[RunEntry]] = {}
    for csv_path in csv_files:
        total += process_csv_file(
            csv_path,
            label_map,
            run_storage,
        )

    logging.info("已收集 %d 个片段，开始写入分割数据集。", total)
    split_and_save_runs(args.dataset_dir, run_storage, args.overwrite)
    logging.info("全部完成，共准备 %d 个样本。", total)


if __name__ == '__main__':
    main()
