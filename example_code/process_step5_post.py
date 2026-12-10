import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from scipy.signal import find_peaks, peak_prominences, peak_widths
from dtaidistance import dtw
from dtaidistance import dtw_ndim

# --- 1. 配置与核心预处理函数 ---

CPU_COUNT = os.cpu_count() or 1

CONFIG = {
    'NOISE_THRESHOLD': 3.0,        # 5% 以下视为底噪
    'TARGET_SAMPLING_INTERVAL': 10000, # 10us (10000ns) 重采样间隔
    'MIN_POINTS': 50,              # 最短序列点数
    'SG_WINDOW': 11,               # 平滑窗口
    'SG_POLY': 2,                  # 平滑阶数
    'DTW_WINDOW_RATIO': 0.1,       # Sakoe-Chiba 相对窗口
    'ALPHA': 0.6,                  # 组合距离中 Morph vs Feature 的权重
    'LAMBDA': 0.4,                 # CVS 的均值权重
    'EPSILON': 1e-9,               # 数值稳定项
    'FRAMEWORK_MAX_WORKERS': max(1, CPU_COUNT),  # 并行处理框架的工作线程数
    'PAIRWISE_MAX_WORKERS': max(1, min(8, CPU_COUNT))       # 框架内 pairwise 任务线程数
}

# 针对论文配图设计的统一配色
PLOT_COLORS = {
    "read_fill": "#4C78A8",
    "read_line": "#1F4E79",
    "write_fill": "#F58518",
    "write_line": "#B05F0A",
    "normalized_read": "#4C78A8",
    "normalized_write": "#F58518",
    "baseline": "#6C757D"
}

FRAMEWORK_COLOR_CYCLE = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#EECA3B",
    "#A0B1DC",
    "#9E6CDA"
]

ROOT_DIR = Path(__file__).parent.resolve()
MERGED_BASE_DIR = ROOT_DIR / 'data' / 'merged_output'

def parse_filename(filepath):
    """从文件名解析框架和算子名"""
    filename = os.path.basename(filepath)
    # 移除后缀
    name_clean = filename.replace('_nsys_merged_final.csv', '')
    # 分割框架和算子名 (按第一个下划线分割)
    parts = name_clean.split('_', 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    else:
        return "unknown", name_clean

def preprocess_throughput_data(filepath):
    """
    单个文件的完整预处理流程
    返回: physical_data (特征用), normalized_data (DTW用), meta 信息
    """
    try:
        df = pd.read_csv(filepath)
        if df.empty: return None, None, None
        
        # 1. 提取读写列并对齐
        df_pivot = df.pivot_table(
            index='timestamp', columns='metricName', values='value', aggfunc='first'
        ).fillna(0)
        
        # 兼容性处理：查找包含 Read/Write 的列名
        read_cols = [c for c in df_pivot.columns if 'Read' in c]
        write_cols = [c for c in df_pivot.columns if 'Write' in c]
        
        if not read_cols or not write_cols:
            return None, None, None
            
        read_col, write_col = read_cols[0], write_cols[0]
        timestamps = df_pivot.index.to_numpy()
        values = df_pivot[[read_col, write_col]].to_numpy() # (T, 2)
        
        # 2. 底噪清洗
        values[values < CONFIG['NOISE_THRESHOLD']] = 0
        
        # 3. 有效区域裁剪
        activity = values.sum(axis=1)
        valid_idx = np.nonzero(activity)[0]
        if len(valid_idx) < 2: return None, None, None
        
        timestamps = timestamps[valid_idx[0]:valid_idx[-1]+1]
        values = values[valid_idx[0]:valid_idx[-1]+1]
        
        # 4. 基于物理时间的重采样
        duration_ns = timestamps[-1] - timestamps[0]
        # 至少保留 MIN_POINTS 个点
        target_points = int(duration_ns / CONFIG['TARGET_SAMPLING_INTERVAL'])
        num_points = max(target_points, CONFIG['MIN_POINTS'])
        
        new_time_axis = np.linspace(timestamps[0], timestamps[-1], num_points)
        f_interp = interp1d(timestamps, values, axis=0, kind='linear')
        physical_data = f_interp(new_time_axis)
        
        # 5. SG 平滑
        window = min(len(physical_data), CONFIG['SG_WINDOW'])
        if window % 2 == 0: window -= 1
        if window >= 3:
            physical_data = savgol_filter(physical_data, window, CONFIG['SG_POLY'], axis=0)
            physical_data[physical_data < 0] = 0
            
        # 6. Z-Score 归一化 (仅用于 DTW)
        means = np.mean(physical_data, axis=0)
        stds = np.std(physical_data, axis=0)
        normalized_data = np.zeros_like(physical_data)
        
        for i in range(2):
            if stds[i] > 1e-6:
                normalized_data[:, i] = (physical_data[:, i] - means[i]) / stds[i]
                
        duration_ns = float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
        if duration_ns <= 0:
            duration_ns = float(CONFIG['TARGET_SAMPLING_INTERVAL'] * max(len(physical_data) - 1, 1))

        if len(physical_data) > 1:
            sample_interval_ns = duration_ns / (len(physical_data) - 1)
        else:
            sample_interval_ns = float(CONFIG['TARGET_SAMPLING_INTERVAL'])

        meta = {
            'duration_ns': duration_ns,
            'sample_interval_ns': sample_interval_ns
        }

        return physical_data, normalized_data, meta

    except Exception as e:
        print(f"Error processing {os.path.basename(filepath)}: {e}")
        return None, None, None

# --- 2. 批量加载函数 ---

def load_dataset(directory_path):
    """
    遍历目录，加载并处理所有算子数据。
    支持 data/merged_output 下按 reports_* 归类的子目录结构。
    返回一个字典，Key 为唯一标识符，Value 为数据包。
    """
    base_path = Path(directory_path)
    dataset = {}

    if not base_path.exists():
        print(f"Directory not found: {base_path}")
        return dataset

    search_targets = [base_path]
    search_targets.extend(
        sorted(p for p in base_path.iterdir() if p.is_dir() and p.name.startswith('reports_'))
    )

    files = []
    seen = set()
    for target in search_targets:
        for csv_path in sorted(target.glob("*_nsys_merged_final.csv")):
            key = csv_path.resolve()
            if key in seen:
                continue
            seen.add(key)
            files.append(csv_path)

    print(f"Found {len(files)} files in {base_path}. Start processing...")

    # 使用 tqdm 显示进度条
    for filepath in tqdm(files, desc="Preprocessing"):
        framework_root, op_name = parse_filename(filepath)
        source_dir_name = filepath.parent.name
        if source_dir_name.startswith('reports_'):
            framework_label = source_dir_name.replace('reports_', '', 1)
        else:
            framework_label = framework_root

        # 唯一键：使用目录派生的框架标签与算子名组合，确保唯一性
        unique_key = f"{framework_label}_{op_name}"

        phys_data, norm_data, meta = preprocess_throughput_data(filepath)

        if phys_data is not None and meta is not None:
            dataset[unique_key] = {
                "framework": framework_label,
                "framework_root": framework_root,
                "operator": op_name,
                "physical": phys_data,   # 用于特征提取 (Mean, Sum, Peaks)
                "normalized": norm_data, # 用于 DTW 计算
                "length": len(phys_data), # 记录序列长度
                "source_dir": source_dir_name,
                "duration_ns": meta.get('duration_ns'),
                "sample_interval_ns": meta.get('sample_interval_ns')
            }

    print(f"Successfully processed {len(dataset)} operators.")
    return dataset


def load_existing_analysis(output_dir):
    """读取已有分析结果，便于缓存命中时复用。"""
    output_dir = Path(output_dir)
    mapping = {
        'features': 'operator_features.csv',
        'pairwise': 'pairwise_dissimilarity_results.csv',
        'cvs': 'framework_cvs_scores.csv'
    }
    results = {}
    for key, filename in mapping.items():
        csv_path = output_dir / filename
        if csv_path.exists():
            try:
                results[key] = pd.read_csv(csv_path)
            except Exception as exc:
                print(f"[Warning] Failed to load {csv_path}: {exc}")
                results[key] = None
        else:
            results[key] = None
    return results


def determine_cached_frameworks(dataset, existing_results, framework_operator_map, force=False):
    """基于历史 CSV 判断哪些框架可以直接复用结果。"""
    if force:
        return set()

    pair_df = existing_results.get('pairwise')
    cvs_df = existing_results.get('cvs')
    feat_df = existing_results.get('features')

    if pair_df is None or cvs_df is None or feat_df is None:
        return set()

    cached = set()
    for framework, ops in framework_operator_map.items():
        ops = sorted(ops)
        feat_ops = feat_df[feat_df['Framework'] == framework]['Operator'].dropna().unique().tolist()
        if set(ops) != set(feat_ops):
            continue

        pair_rows = pair_df[pair_df['Framework'] == framework]
        expected_pairs = len(ops) * (len(ops) - 1) // 2
        if expected_pairs and len(pair_rows) < expected_pairs:
            continue

        cvs_rows = cvs_df[cvs_df['Framework'] == framework]
        if cvs_rows.empty:
            continue

        cached.add(framework)

    return cached

# --- 3. 查询接口 ---

def get_operator_data(dataset, framework, operator_name):
    """
    查询函数：通过框架名和算子名获取数据
    """
    # 尝试构建 key
    key = f"{framework}_{operator_name}"
    
    if key in dataset:
        return dataset[key]
    else:
        print(f"[Warning] Operator not found: {key}")
        return None
    
# --- 4. 核心距离与特征工具函数 ---

def dependent_dtw_distance(seq_a, seq_b, window_ratio=CONFIG['DTW_WINDOW_RATIO']):
    """计算 Dependent MD-DTW 并按路径长度归一化。"""
    if seq_a is None or seq_b is None:
        return None

    len_a = len(seq_a)
    len_b = len(seq_b)
    if len_a == 0 or len_b == 0:
        return None

    window = max(1, int(window_ratio * max(len_a, len_b)))
    window = max(window, abs(len_a - len_b))

    try:
        dist = dtw_ndim.distance(
            np.asarray(seq_a, dtype=np.double),
            np.asarray(seq_b, dtype=np.double),
            window=window,
            use_c=True
        )
    except Exception as exc:
        print(f"[Warning] DTW computation failed: {exc}")
        return None

    norm_factor = max(len_a + len_b, CONFIG['EPSILON'])
    return float(dist) / norm_factor


def normalize_series(values, eps=CONFIG['EPSILON']):
    """最小-最大归一化，返回 [0,1] 区间。"""
    if not values:
        return []

    vmin = min(values)
    vmax = max(values)
    if (vmax - vmin) <= eps:
        return [0.0 for _ in values]

    scale = vmax - vmin
    return [(val - vmin) / scale for val in values]


def compute_feature_covariance(feature_matrix, epsilon=CONFIG['EPSILON']):
    """计算协方差矩阵及其伪逆。"""
    if not feature_matrix or len(feature_matrix) < 2:
        return None, None

    mat = np.vstack(feature_matrix)
    cov = np.cov(mat, rowvar=False, bias=False)
    cov += np.eye(cov.shape[0]) * epsilon

    try:
        cov_inv = np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        cov_inv = None

    return cov, cov_inv


def mahalanobis_distance(vec_a, vec_b, cov_inv):
    """根据协方差逆计算 Mahalanobis 距离。"""
    if cov_inv is None or vec_a is None or vec_b is None:
        return 0.0

    diff = np.asarray(vec_a, dtype=float) - np.asarray(vec_b, dtype=float)
    dist_sq = diff @ cov_inv @ diff.T
    dist_sq = max(float(dist_sq), 0.0)
    return float(np.sqrt(dist_sq))


def _compute_pair_entry(task):
    """计算单个算子对的距离结果。"""
    key_a, key_b, dataset, cov_inv = task
    data_a = dataset.get(key_a)
    data_b = dataset.get(key_b)

    if data_a is None or data_b is None:
        return None

    norm_a = data_a.get('normalized')
    norm_b = data_b.get('normalized')
    feat_a = data_a.get('feature_vector')
    feat_b = data_b.get('feature_vector')
    if norm_a is None or norm_b is None or feat_a is None or feat_b is None:
        return None

    morph_dist = dependent_dtw_distance(
        norm_a,
        norm_b,
        window_ratio=CONFIG['DTW_WINDOW_RATIO']
    )
    if morph_dist is None:
        return None

    feat_dist = mahalanobis_distance(
        feat_a,
        feat_b,
        cov_inv
    )

    return {
        'Framework': data_a['framework'],
        'Operator_A': data_a['operator'],
        'Operator_B': data_b['operator'],
        'Morphological_Distance': morph_dist,
        'Feature_Distance': feat_dist
    }

def _process_framework_job(job):
    """单个框架的复合距离与 CVS 计算逻辑。"""
    framework, fw_keys, dataset, cov_inv = job

    if len(fw_keys) < 2:
        return {
            'framework': framework,
            'pairs': [],
            'summary': None,
            'warning': f"[Warning] Framework '{framework}' has fewer than 2 operators; skipping pairwise metrics."
        }
    print(f"开始处理 {framework} ......")
    pair_entries = []
    pair_tasks = []
    for idx_a in range(len(fw_keys)):
        for idx_b in range(idx_a + 1, len(fw_keys)):
            pair_tasks.append((fw_keys[idx_a], fw_keys[idx_b], dataset, cov_inv))

    max_pair_workers = min(CONFIG['PAIRWISE_MAX_WORKERS'], len(pair_tasks))
    if max_pair_workers > 1:
        with ThreadPoolExecutor(max_workers=max_pair_workers) as executor:
            for entry in executor.map(_compute_pair_entry, pair_tasks):
                if entry:
                    pair_entries.append(entry)
    else:
        for task in pair_tasks:
            entry = _compute_pair_entry(task)
            if entry:
                pair_entries.append(entry)

    if not pair_entries:
        return {
            'framework': framework,
            'pairs': [],
            'summary': None,
            'warning': f"[Warning] No valid pairwise entries for framework '{framework}'."
        }

    morph_norms = normalize_series([p['Morphological_Distance'] for p in pair_entries])
    feat_norms = normalize_series([p['Feature_Distance'] for p in pair_entries])

    composite_values = []
    for idx, entry in enumerate(pair_entries):
        entry['Morphological_Distance_Normalized'] = morph_norms[idx]
        entry['Feature_Distance_Normalized'] = feat_norms[idx]
        # 计算总距离
        entry['Composite_Distance'] = (
            CONFIG['ALPHA'] * morph_norms[idx] +
            (1 - CONFIG['ALPHA']) * feat_norms[idx]
        )
        composite_values.append(entry['Composite_Distance'])

    mean_val = float(np.mean(composite_values))
    # 总体方差（np.var 默认 ddof=0）
    var_val = float(np.var(composite_values))
    
    # 计算CVS
    summary = {
        'Framework': framework,
        'PairCount': len(composite_values),
        'MeanCompositeDistance': mean_val,
        'VarianceCompositeDistance': var_val,
        'CVS': var_val + CONFIG['LAMBDA'] * mean_val
    }
    print(f"结束处理 {framework} ......")
    return {
        'framework': framework,
        'pairs': pair_entries,
        'summary': summary,
        'warning': None
    }

def recompute_composite_from_cache(output_dir, target_frameworks=None):
    """仅基于已有 pairwise 结果重新计算 Composite_Distance 与 CVS。"""
    output_dir = Path(output_dir)
    pairwise_path = output_dir / "pairwise_dissimilarity_results.csv"
    if not pairwise_path.exists():
        print(f"[Composite] Cannot find {pairwise_path}.")
        return

    try:
        pairwise_df = pd.read_csv(pairwise_path)
    except Exception as exc:
        print(f"[Composite] Failed to load pairwise results: {exc}")
        return

    if pairwise_df.empty:
        print("[Composite] Pairwise result table is empty; nothing to update.")
        return

    required_cols = {
        'Framework',
        'Morphological_Distance_Normalized',
        'Feature_Distance_Normalized'
    }
    missing_cols = [col for col in required_cols if col not in pairwise_df.columns]
    if missing_cols:
        print(f"[Composite] Missing required columns for recomputation: {', '.join(missing_cols)}")
        return

    if target_frameworks:
        target_set = set(target_frameworks)
        mask = pairwise_df['Framework'].isin(target_set)
        if not mask.any():
            printable = ", ".join(sorted(target_set))
            print(f"[Composite] Target frameworks not present in cached results: {printable}")
            return
    else:
        mask = pd.Series(True, index=pairwise_df.index)

    has_norm = (
        pairwise_df['Morphological_Distance_Normalized'].notna() &
        pairwise_df['Feature_Distance_Normalized'].notna()
    )
    update_mask = mask & has_norm

    if not update_mask.any():
        print("[Composite] No rows contain normalized distances for recomputation.")
        return

    pairwise_df.loc[update_mask, 'Composite_Distance'] = (
        CONFIG['ALPHA'] * pairwise_df.loc[update_mask, 'Morphological_Distance_Normalized'] +
        (1 - CONFIG['ALPHA']) * pairwise_df.loc[update_mask, 'Feature_Distance_Normalized']
    )

    pairwise_df.to_csv(pairwise_path, index=False)
    updated_frameworks = sorted(pairwise_df.loc[update_mask, 'Framework'].unique())
    print(f"[Composite] Updated composite distances for frameworks: {', '.join(updated_frameworks)}")

    cvs_records = []
    for framework in updated_frameworks:
        fw_rows = pairwise_df[pairwise_df['Framework'] == framework]
        composites = fw_rows['Composite_Distance'].dropna().to_numpy()
        if composites.size == 0:
            continue
        mean_val = float(np.mean(composites))

        var_val = float(np.var(composites))
        cvs_records.append({
            'Framework': framework,
            'PairCount': int(len(composites)),
            'MeanCompositeDistance': mean_val,
            'VarianceCompositeDistance': var_val,
            'CVS': var_val + CONFIG['LAMBDA'] * mean_val
        })

    cvs_path = output_dir / "framework_cvs_scores.csv"
    new_cvs_df = pd.DataFrame(cvs_records)

    if cvs_path.exists():
        try:
            existing_cvs_df = pd.read_csv(cvs_path)
        except Exception as exc:
            print(f"[Composite] Failed to load existing CVS table: {exc}")
            existing_cvs_df = pd.DataFrame()
    else:
        existing_cvs_df = pd.DataFrame()

    if new_cvs_df.empty:
        print("[Composite] No CVS rows were recomputed (missing composites).")
        return

    if not existing_cvs_df.empty:
        keep_existing = existing_cvs_df[~existing_cvs_df['Framework'].isin(updated_frameworks)]
        final_cvs_df = pd.concat([keep_existing, new_cvs_df], ignore_index=True)
    else:
        final_cvs_df = new_cvs_df

    final_cvs_df.to_csv(cvs_path, index=False)
    print(f"[Composite] Updated CVS scores for frameworks: {', '.join(updated_frameworks)}")

    if cvs_path.exists():
        df_cvs = pd.read_csv(cvs_path)
        if not df_cvs.empty:
            print("\n[Summary] Framework CVS leaderboard (lower is better):")
            df_cvs = df_cvs.sort_values(by="CVS")
            print("=" * 80)
            print(f"{'Framework':<20} | {'Pairs':<6} | {'Mean':<10} | {'Var':<10} | {'CVS':<10}")
            print("-" * 80)
            for _, row in df_cvs.iterrows():
                print(f"{row['Framework']:<20} | {int(row['PairCount']):<6} | {row['MeanCompositeDistance']:<10.4f} | {row['VarianceCompositeDistance']:<10.4f} | {row['CVS']:<10.4f}")
            print("=" * 80)
        else:
            print("[Summary] CVS table is empty.")
    else:
        print("[Summary] No CVS table found at analysis_output/framework_cvs_scores.csv")

# --- 特征提取与结果保存 ---
def extract_feature_vector(dataset, framework, operator_name):
    """
    为指定算子提取微观泄露特征（密度、显著度、突发度）。
    Key = f"{framework}_{operator_name}"。
    输出:
      - features_dict: {feature_name: value}
      - feature_vector: numpy array（read 特征在前，write 特征在后）
    特征（每个通道顺序）:
      peak_density, avg_prominence, burstiness_index
    共 3 * 2 = 6 维。
    """
    key = f"{framework}_{operator_name}"
    if key not in dataset:
        print(f"[Warning] Operator not found: {key}")
        return None, None

    norm = dataset[key].get('normalized')
    if norm is None:
        print("[Warning] Normalized data missing.")
        return None, None

    duration_ns = dataset[key].get('duration_ns', 0.0) or 0.0
    sample_interval_ns = dataset[key].get('sample_interval_ns', CONFIG['TARGET_SAMPLING_INTERVAL']) or CONFIG['TARGET_SAMPLING_INTERVAL']
    duration_sec = duration_ns / 1e9
    sample_interval_sec = max(sample_interval_ns / 1e9, CONFIG['EPSILON'])

    if duration_sec <= CONFIG['EPSILON']:
        duration_sec = sample_interval_sec * max(norm.shape[0] - 1, 1)

    features = []
    features_dict = {}
    channels = ['read', 'write']

    for ch in range(2):
        sig = np.asarray(norm[:, ch], dtype=float)
        peaks, _ = find_peaks(sig)
        peak_count = int(len(peaks))
        peak_density = peak_count / max(duration_sec, CONFIG['EPSILON'])

        if peak_count > 0:
            prominences = peak_prominences(sig, peaks)[0]
            avg_prom = float(np.mean(prominences))

            widths_samples = peak_widths(sig, peaks, rel_height=0.5)[0]
            widths_time = widths_samples * sample_interval_sec
            mean_width = float(np.mean(widths_time)) if len(widths_time) > 0 else 0.0
            max_width = float(np.max(widths_time)) if len(widths_time) > 0 else 0.0
            if mean_width <= CONFIG['EPSILON']:
                burstiness = 0.0
            else:
                burstiness = max_width / mean_width
        else:
            avg_prom = 0.0
            burstiness = 0.0

        ch_features = [peak_density, avg_prom, burstiness]
        features.extend(ch_features)

        base = f"{channels[ch]}_"
        features_dict.update({
            base + "peak_density": peak_density,
            base + "avg_prominence": avg_prom,
            base + "burstiness_index": burstiness
        })

    feature_vector = np.array(features, dtype=float)
    return features_dict, feature_vector

def save_analysis_results(dataset, output_dir="analysis_output", force=False, override_frameworks=None):
    """
    计算指标并支持缓存：
      - operator_features.csv: 微观特征
      - pairwise_dissimilarity_results.csv: 框架内距离
      - framework_cvs_scores.csv: 框架 CVS 评分
        若检测到已有同框架数据且未开启 --force，则直接复用历史结果。
        当 override_frameworks 提供时，仅重新计算这些框架并在写回前清理旧结果。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    existing_results = load_existing_analysis(output_dir)
    framework_operator_map = {}
    for data in dataset.values():
        fw = data['framework']
        op = data['operator']
        framework_operator_map.setdefault(fw, set()).add(op)

    available_frameworks = sorted(framework_operator_map.keys())
    available_set = set(available_frameworks)
    requested_set = set(override_frameworks or [])

    if requested_set:
        missing = requested_set - available_set
        if missing:
            missing_list = ", ".join(sorted(missing))
            print(f"[Warning] Requested frameworks not found in dataset and will be skipped: {missing_list}")
        frameworks_to_compute = sorted(available_set & requested_set)
        cached_frameworks = set()
    else:
        cached_frameworks = determine_cached_frameworks(dataset, existing_results, framework_operator_map, force=force)
        frameworks_to_compute = sorted(available_set - cached_frameworks)

    if cached_frameworks:
        cached_list = ", ".join(sorted(cached_frameworks))
        print(f"[Cache] Reusing previous results for frameworks: {cached_list}")

    if requested_set and not frameworks_to_compute:
        print("[Analysis] No overlapping frameworks found for the provided directory; nothing to update.")
        return

    if not frameworks_to_compute:
        print("[Analysis] No frameworks require recomputation (use --force to override cache).")

    # --- 1. 特征提取（仅针对需要重算的框架） ---
    feature_records = []
    feature_matrix = []

    for key, data in dataset.items():
        fw = data['framework']
        if fw not in frameworks_to_compute:
            continue
        op = data['operator']
        feat_dict, feat_vec = extract_feature_vector(dataset, fw, op)
        if feat_vec is None:
            continue

        dataset[key]['feature_vector'] = feat_vec
        dataset[key]['feature_dict'] = feat_dict

        record = {'Framework': fw, 'Operator': op}
        record.update(feat_dict)
        feature_records.append(record)
        feature_matrix.append(feat_vec)

    cov_matrix, cov_inv = compute_feature_covariance(feature_matrix)
    if frameworks_to_compute and cov_matrix is None:
        print("[Warning] Unable to compute feature covariance; Mahalanobis distance will be zero.")

    if not frameworks_to_compute:
        cov_inv = None

    existing_features_df = existing_results.get('features')
    new_features_df = pd.DataFrame(feature_records) if feature_records else pd.DataFrame()
    if existing_features_df is not None:
        if requested_set:
            keep_existing = existing_features_df[~existing_features_df['Framework'].isin(frameworks_to_compute)]
        else:
            filtered_existing = existing_features_df[existing_features_df['Framework'].isin(available_frameworks)]
            keep_existing = filtered_existing[~filtered_existing['Framework'].isin(frameworks_to_compute)]
        final_features_df = pd.concat([keep_existing, new_features_df], ignore_index=True)
    else:
        final_features_df = new_features_df

    if not final_features_df.empty:
        feats_path = output_dir / "operator_features.csv"
        final_features_df.to_csv(feats_path, index=False)
        print(f"Saved feature vectors to {feats_path}")
    else:
        print("No feature records to save.")

    # --- 3. 框架内距离与 CVS ---
    print(f"\n[Analysis] Starting composite metric calculation for {len(frameworks_to_compute)} frameworks (recompute queue)...")

    pairwise_records_new = []
    framework_cvs_new = []

    framework_jobs = [
        (framework, [k for k, v in dataset.items() if v['framework'] == framework and v.get('normalized') is not None], dataset, cov_inv)
        for framework in frameworks_to_compute
    ]

    max_workers = CONFIG['FRAMEWORK_MAX_WORKERS']
    framework_results = []
    if framework_jobs:
        if max_workers and max_workers > 1 and len(framework_jobs) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                for result in executor.map(_process_framework_job, framework_jobs):
                    framework_results.append(result)
        else:
            for job in framework_jobs:
                framework_results.append(_process_framework_job(job))

    for result in framework_results:
        if result.get('warning'):
            print(result['warning'])
        if result.get('pairs'):
            pairwise_records_new.extend(result['pairs'])
        if result.get('summary'):
            framework_cvs_new.append(result['summary'])

    existing_pairwise_df = existing_results.get('pairwise')
    existing_cvs_df = existing_results.get('cvs')

    new_pairwise_df = pd.DataFrame(pairwise_records_new) if pairwise_records_new else pd.DataFrame()
    if existing_pairwise_df is not None:
        if requested_set:
            keep_existing_pairs = existing_pairwise_df[~existing_pairwise_df['Framework'].isin(frameworks_to_compute)]
        else:
            filtered_pairs = existing_pairwise_df[existing_pairwise_df['Framework'].isin(available_frameworks)]
            keep_existing_pairs = filtered_pairs[~filtered_pairs['Framework'].isin(frameworks_to_compute)]
        final_pairwise_df = pd.concat([keep_existing_pairs, new_pairwise_df], ignore_index=True)
    else:
        final_pairwise_df = new_pairwise_df

    if not final_pairwise_df.empty:
        dissim_path = output_dir / "pairwise_dissimilarity_results.csv"
        final_pairwise_df.to_csv(dissim_path, index=False)
        print(f"Saved pairwise dissimilarities to {dissim_path}")
    else:
        print("No pairwise dissimilarity records to save.")

    new_cvs_df = pd.DataFrame(framework_cvs_new) if framework_cvs_new else pd.DataFrame()
    if existing_cvs_df is not None:
        if requested_set:
            keep_existing_cvs = existing_cvs_df[~existing_cvs_df['Framework'].isin(frameworks_to_compute)]
        else:
            filtered_cvs = existing_cvs_df[existing_cvs_df['Framework'].isin(available_frameworks)]
            keep_existing_cvs = filtered_cvs[~filtered_cvs['Framework'].isin(frameworks_to_compute)]
        final_cvs_df = pd.concat([keep_existing_cvs, new_cvs_df], ignore_index=True)
    else:
        final_cvs_df = new_cvs_df

    if not final_cvs_df.empty:
        cvs_path = output_dir / "framework_cvs_scores.csv"
        final_cvs_df.to_csv(cvs_path, index=False)
        print(f"Saved CVS scores to {cvs_path}")
    else:
        print("No CVS scores to save.")

# --- 使用示例 ---
def parse_arguments():
    parser = argparse.ArgumentParser(description="Post-process merged throughput data and compute CVS metrics.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(MERGED_BASE_DIR),
        help="Directory containing merged operator CSV files."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis_output",
        help="Directory to store analysis outputs."
    )
    parser.add_argument(
        "--process-dir",
        type=str,
        help="If provided, only process operators under this directory and refresh their frameworks in the cached results."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation for all frameworks, ignoring cached CSV results."
    )
    parser.add_argument(
        "--recompute-composite-only",
        action="store_true",
        help="Skip raw data processing and only recompute Composite_Distance/CVS from cached results."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    target_dir = args.process_dir or args.data_dir
    data_dir = Path(target_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser()

    if args.recompute_composite_only:
        recompute_composite_from_cache(output_dir)
        exit()

    all_operators = load_dataset(data_dir)

    if not all_operators:
        print("未加载到任何数据，请检查路径。")
        exit()

    override_frameworks = None
    if args.process_dir:
        override_frameworks = sorted({v['framework'] for v in all_operators.values()})

    save_analysis_results(
        all_operators,
        output_dir=output_dir,
        force=args.force,
        override_frameworks=override_frameworks
    )

    available_frameworks = list(set(v['framework'] for v in all_operators.values()))
    
    cvs_table_path = output_dir / "framework_cvs_scores.csv"
    if cvs_table_path.exists():
        df_cvs = pd.read_csv(cvs_table_path)
        if not df_cvs.empty:
            print("\n[Summary] Framework CVS leaderboard (lower is better):")
            df_cvs = df_cvs.sort_values(by="CVS")
            print("=" * 80)
            print(f"{'Framework':<20} | {'Pairs':<6} | {'Mean':<10} | {'Var':<10} | {'CVS':<10}")
            print("-" * 80)
            for _, row in df_cvs.iterrows():
                print(f"{row['Framework']:<20} | {int(row['PairCount']):<6} | {row['MeanCompositeDistance']:<10.4f} | {row['VarianceCompositeDistance']:<10.4f} | {row['CVS']:<10.4f}")
            print("=" * 80)
        else:
            print("[Summary] CVS table is empty.")
    else:
        print("[Summary] No CVS table found at analysis_output/framework_cvs_scores.csv")
    
    # --- 测试 2: 特征提取 ---
    # 选取第一个算子进行测试
    first_key = list(all_operators.keys())[0]
    test_fw = all_operators[first_key]['framework']
    test_op = all_operators[first_key]['operator']
    
    print(f"\n[Test] Extracting features for: {test_fw} / {test_op} ...")
    feat_dict, feat_vec = extract_feature_vector(all_operators, test_fw, test_op)
    
    if feat_dict:
        print(f"Feature Vector Shape: {feat_vec.shape} (Expected: (6,))")
        print("Read Channel Features:")
        read_feats = {k: v for k, v in feat_dict.items() if k.startswith('read_')}
        for k, v in read_feats.items():
            print(f"  {k}: {v:.4f}")
        
        print("Write Channel Features:")
        write_feats = {k: v for k, v in feat_dict.items() if k.startswith('write_')}
        for k, v in write_feats.items():
            print(f"  {k}: {v:.4f}")