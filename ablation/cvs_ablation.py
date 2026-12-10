#!/usr/bin/env python3
"""消融档位 CVS 计算（核心距离/特征/公式逐段取自 参考代码/process_step5_post.py）。

CVS = Var(Composite) + 0.4 * Mean(Composite)，其中
Composite = 0.6 * DTW_norm + 0.4 * Mahalanobis_norm（框架内所有样本对，
两距离各自 min-max 归一；协方差由全部档位样本特征池化 + eps*I 后取伪逆）。

样本粒度 --sample：
  model  每档每模型一条序列（merged csv 全文件，step5 原语义；需 >=2 模型）
  run    每档每个 run 一条序列
输出：analysis_output/{operator_features,pairwise_dissimilarity_results,
framework_cvs_scores}.csv（命名沿用 step5）
"""

import argparse
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from dtaidistance import dtw_ndim
from scipy.signal import find_peaks, peak_prominences, peak_widths
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import configs  # noqa: E402
from show_ablation import preprocess_throughput_data  # noqa: E402

# --- step5 同款参数 ---
CVS_CONFIG = {
    'DTW_WINDOW_RATIO': 0.1,
    'ALPHA': 0.6,
    'LAMBDA': 0.4,
    'EPSILON': 1e-9,
    'PAIRWISE_MAX_WORKERS': 8,
}

MERGED_BASE_DIR = configs.HERE / 'data' / 'merged_output'
OUT_DIR = configs.HERE / 'analysis_output'


# --- 以下四个函数与 step5 逐行一致 ---
def dependent_dtw_distance(seq_a, seq_b,
                           window_ratio=CVS_CONFIG['DTW_WINDOW_RATIO']):
    if seq_a is None or seq_b is None:
        return None
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0 or len_b == 0:
        return None
    window = max(1, int(window_ratio * max(len_a, len_b)))
    window = max(window, abs(len_a - len_b))
    try:
        dist = dtw_ndim.distance(np.asarray(seq_a, dtype=np.double),
                                 np.asarray(seq_b, dtype=np.double),
                                 window=window, use_c=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[Warning] DTW failed: {exc}")
        return None
    return float(dist) / max(len_a + len_b, CVS_CONFIG['EPSILON'])


def normalize_series(values, eps=CVS_CONFIG['EPSILON']):
    if not values:
        return []
    vmin, vmax = min(values), max(values)
    if (vmax - vmin) <= eps:
        return [0.0 for _ in values]
    scale = vmax - vmin
    return [(v - vmin) / scale for v in values]


def mahalanobis_distance(vec_a, vec_b, cov_inv):
    if cov_inv is None or vec_a is None or vec_b is None:
        return 0.0
    diff = np.asarray(vec_a, dtype=float) - np.asarray(vec_b, dtype=float)
    dist_sq = diff @ cov_inv @ diff.T
    return float(np.sqrt(max(float(dist_sq), 0.0)))


def extract_feature_vector(norm, meta, n_channels=2):
    """step5 extract_feature_vector 同款（6 维：read/write 各 3 维）。"""
    duration_ns = meta.get('duration_ns', 0.0) or 0.0
    sample_interval_ns = meta.get('sample_interval_ns',
                                  10_000.0) or 10_000.0
    duration_sec = duration_ns / 1e9
    sample_interval_sec = max(sample_interval_ns / 1e9, CVS_CONFIG['EPSILON'])
    if duration_sec <= CVS_CONFIG['EPSILON']:
        duration_sec = sample_interval_sec * max(norm.shape[0] - 1, 1)

    features = []
    for ch in range(n_channels):
        sig = np.asarray(norm[:, ch], dtype=float)
        peaks, _ = find_peaks(sig)
        peak_count = len(peaks)
        peak_density = peak_count / max(duration_sec, CVS_CONFIG['EPSILON'])
        if peak_count > 0:
            avg_prom = float(np.mean(peak_prominences(sig, peaks)[0]))
            widths = peak_widths(sig, peaks, rel_height=0.5)[0]
            widths_time = widths * sample_interval_sec
            mean_w = float(np.mean(widths_time)) if len(widths_time) else 0.0
            max_w = float(np.max(widths_time)) if len(widths_time) else 0.0
            burstiness = max_w / mean_w if mean_w > CVS_CONFIG['EPSILON'] else 0.0
        else:
            avg_prom, burstiness = 0.0, 0.0
        features.extend([peak_density, avg_prom, burstiness])
    return np.array(features, dtype=float)


# --- 数据加载（粒度可选） ---
def load_dataset(sample_unit, models, channel='total'):
    dataset = {}
    for cfg in configs.CONFIG_LABELS:
        for model in models:
            path = (MERGED_BASE_DIR / f"reports_{cfg}" /
                    f"{cfg}_{model}_nsys_merged_final.csv")
            if not path.exists():
                continue
            df = pd.read_csv(path)
            if sample_unit == 'model':
                groups = [('whole', df)]
            else:
                groups = [(name, g) for name, g in df.groupby('nvtxName')]
            for name, g in groups:
                physical, normalized, meta = preprocess_throughput_data(
                    g, channel=channel)
                if physical is None:
                    continue
                key = f"{cfg}_{model}_{name}"
                dataset[key] = {
                    "framework": cfg, "model": model, "unit": name,
                    "operator": f"{model}_{name}",
                    "physical": physical, "normalized": normalized,
                    "feature_vector": extract_feature_vector(normalized, meta),
                    "duration_ns": meta['duration_ns'],
                }
    return dataset


def compute_pair(task):
    key_a, key_b, dataset, cov_inv = task
    a, b = dataset[key_a], dataset[key_b]
    morph = dependent_dtw_distance(a['normalized'], b['normalized'])
    if morph is None:
        return None
    feat = mahalanobis_distance(a['feature_vector'], b['feature_vector'],
                                cov_inv)
    return {
        'Framework': a['framework'],
        'Operator_A': a['operator'], 'Operator_B': b['operator'],
        'Morphological_Distance': morph, 'Feature_Distance': feat,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sample', choices=['model', 'run'], default='run')
    ap.add_argument('--channel', default='total', choices=['total', 'cpu'])
    ap.add_argument('--models', nargs='*',
                    default=configs.ACTIVE_MODELS)
    ap.add_argument('--out-dir', default=str(OUT_DIR))
    args = ap.parse_args()

    print(f"sample unit = {args.sample}, models = {args.models}")
    dataset = load_dataset(args.sample, args.models, channel=args.channel)
    if not dataset:
        sys.exit("no samples; run the collection pipeline first")
    print(f"{len(dataset)} samples loaded")

    # 特征协方差（全部档位池化，step5 同款）
    feats = [v['feature_vector'] for v in dataset.values()]
    mat = np.vstack(feats)
    cov = np.cov(mat, rowvar=False, bias=False)
    cov += np.eye(cov.shape[0]) * CVS_CONFIG['EPSILON']
    cov_inv = np.linalg.pinv(cov)

    by_cfg = {}
    for key, v in dataset.items():
        by_cfg.setdefault(v['framework'], []).append(key)

    rows = []
    cvs_rows = []
    for cfg in configs.CONFIG_LABELS:
        keys = sorted(by_cfg.get(cfg, []))
        if len(keys) < 2:
            print(f"[{cfg}] 样本不足(<2)，跳过 pair 计算")
            continue
        tasks = [(keys[i], keys[j], dataset, cov_inv)
                 for i in range(len(keys)) for j in range(i + 1, len(keys))]
        with ThreadPoolExecutor(
                max_workers=min(CVS_CONFIG['PAIRWISE_MAX_WORKERS'],
                                len(tasks))) as ex:
            pairs = [p for p in ex.map(compute_pair, tasks) if p]
        if not pairs:
            print(f"[{cfg}] 无有效 pair")
            continue
        morph_norms = normalize_series(
            [p['Morphological_Distance'] for p in pairs])
        feat_norms = normalize_series(
            [p['Feature_Distance'] for p in pairs])
        composites = []
        for i, p in enumerate(pairs):
            p['Morphological_Distance_Normalized'] = morph_norms[i]
            p['Feature_Distance_Normalized'] = feat_norms[i]
            p['Composite_Distance'] = (
                CVS_CONFIG['ALPHA'] * morph_norms[i]
                + (1 - CVS_CONFIG['ALPHA']) * feat_norms[i])
            composites.append(p['Composite_Distance'])
        mean_val = float(np.mean(composites))
        var_val = float(np.var(composites))
        cvs = var_val + CVS_CONFIG['LAMBDA'] * mean_val
        rows.extend(pairs)
        cvs_rows.append({
            'Framework': cfg, 'SampleUnit': args.sample,
            'Channel': args.channel,
            'PairCount': len(composites),
            'MeanCompositeDistance': mean_val,
            'VarianceCompositeDistance': var_val, 'CVS': cvs,
        })
        print(f"[{cfg}] pairs={len(composites)} mean={mean_val:.4f} "
              f"var={var_val:.6f} CVS={cvs:.4f}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        'Framework': k, 'Operator': v['operator'],
        **{f'feat{i}': v['feature_vector'][i] for i in range(6)}}
        for k, v in dataset.items()]).to_csv(
        out / 'operator_features.csv', index=False)
    pd.DataFrame(rows).to_csv(
        out / 'pairwise_dissimilarity_results.csv', index=False)
    pd.DataFrame(cvs_rows).sort_values('CVS').to_csv(
        out / 'framework_cvs_scores.csv', index=False)
    print(f"-> {out}/framework_cvs_scores.csv")


if __name__ == '__main__':
    main()
