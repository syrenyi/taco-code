import os
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks, peak_prominences, peak_widths
from dtaidistance import dtw
from dtaidistance import dtw_ndim

# --- 1. 配置与核心预处理函数 ---

CONFIG = {
    'NOISE_THRESHOLD': 3.0,        # 5% 以下视为底噪
    'TARGET_SAMPLING_INTERVAL': 10000, # 10us (10000ns) 重采样间隔
    'MIN_POINTS': 50,              # 最短序列点数
    'SG_WINDOW': 11,               # 平滑窗口
    'SG_POLY': 2                   # 平滑阶数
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
    返回: physical_data (特征用), normalized_data (DTW用)
    """
    try:
        df = pd.read_csv(filepath)
        if df.empty: return None, None
        
        # 1. 提取读写列并对齐
        df_pivot = df.pivot_table(
            index='timestamp', columns='metricName', values='value', aggfunc='first'
        ).fillna(0)
        
        # 兼容性处理：查找包含 Read/Write 的列名
        read_cols = [c for c in df_pivot.columns if 'Read' in c]
        write_cols = [c for c in df_pivot.columns if 'Write' in c]
        
        if not read_cols or not write_cols:
            return None, None
            
        read_col, write_col = read_cols[0], write_cols[0]
        timestamps = df_pivot.index.to_numpy()
        values = df_pivot[[read_col, write_col]].to_numpy() # (T, 2)
        
        # 2. 底噪清洗
        values[values < CONFIG['NOISE_THRESHOLD']] = 0
        
        # 3. 有效区域裁剪
        activity = values.sum(axis=1)
        valid_idx = np.nonzero(activity)[0]
        if len(valid_idx) < 2: return None, None
        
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
                
        return physical_data, normalized_data

    except Exception as e:
        print(f"Error processing {os.path.basename(filepath)}: {e}")
        return None, None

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

        phys_data, norm_data = preprocess_throughput_data(filepath)

        if phys_data is not None:
            dataset[unique_key] = {
                "framework": framework_label,
                "framework_root": framework_root,
                "operator": op_name,
                "physical": phys_data,   # 用于特征提取 (Mean, Sum, Peaks)
                "normalized": norm_data, # 用于 DTW 计算
                "length": len(phys_data), # 记录序列长度
                "source_dir": source_dir_name
            }

    print(f"Successfully processed {len(dataset)} operators.")
    return dataset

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

# --- 4. 绘图展示 ---
def visualize_single_operator(physical_data, normalized_data, title="Operator Visualization",
                              sampling_interval_ns=10000, save_path=None, axes=None, show=False):
    """
    绘制单个算子的预处理结果：
    上图：物理百分比数据 (用于特征提取)
    下图：Z-score 归一化数据 (用于 DTW)
    axes: (ax_physical, ax_normalized)，若提供则将结果绘制到已有子图中
    """
    if physical_data is None:
        print("无数据可绘图")
        return

    # 生成时间轴 (单位: ms)
    num_points = len(physical_data)
    time_axis = np.arange(num_points) * sampling_interval_ns / 1e6  # ns -> ms
    created_fig = axes is None

    if created_fig:
        fig, axes_local = plt.subplots(1, 1, figsize=(12, 4), sharex=True)
        ax1 = axes_local
    else:
        ax1 = axes
        fig = ax1.figure

    # --- 1. 物理数据绘图 ---
    ax1.fill_between(
        time_axis,
        physical_data[:, 0],
        color=PLOT_COLORS['read_fill'],
        alpha=0.35,
        label='Read Area'
    )
    ax1.plot(
        time_axis,
        physical_data[:, 0],
        color=PLOT_COLORS['read_line'],
        linewidth=1.6,
        label='Read Peak'
    )

    ax1.fill_between(
        time_axis,
        physical_data[:, 1],
        color=PLOT_COLORS['write_fill'],
        alpha=0.35,
        label='Write Area'
    )
    ax1.plot(
        time_axis,
        physical_data[:, 1],
        color=PLOT_COLORS['write_line'],
        linewidth=1.6,
        label='Write Peak'
    )

    ax1.set_ylabel("Throughput (%)", fontsize=16)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper right')
    ax1.set_ylim(bottom=0)
    # ax1.set_title(f"{title} - Physical", fontsize=14)

    # # --- 2. 归一化数据绘图 ---
    # ax2.plot(
    #     time_axis,
    #     normalized_data[:, 0],
    #     color=PLOT_COLORS['normalized_read'],
    #     alpha=0.9,
    #     linewidth=1.2,
    #     label='Read (Z-score)'
    # )
    # ax2.plot(
    #     time_axis,
    #     normalized_data[:, 1],
    #     color=PLOT_COLORS['normalized_write'],
    #     alpha=0.9,
    #     linewidth=1.2,
    #     label='Write (Z-score)'
    # )

    # ax2.axhline(0, color=PLOT_COLORS['baseline'], linewidth=0.9, linestyle='--')

    # ax2.set_ylabel("Standard Deviations", fontsize=16)
    # ax2.set_xlabel("Time (ms)")
    # ax2.grid(True, linestyle='--', alpha=0.5)
    # ax2.legend(loc='upper right')
    # ax2.set_title(f"{title} - Normalized", fontsize=14)

    if created_fig:
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
    else:
        if save_path:
            raise ValueError("Cannot use save_path when drawing on provided axes.")
    return fig if created_fig else ax1.figure

def compare_operators(op1_data, op1_name, op2_data, op2_name, sampling_interval_ns=10000, save_path=None):
    """
    对比两个算子的物理波形 (Read/Write 分开展示)
    用于直观评估两个算子是否"长得像"
    """
    if op1_data is None or op2_data is None: return

    # 生成时间轴
    t1 = np.arange(len(op1_data)) * sampling_interval_ns / 1e6
    t2 = np.arange(len(op2_data)) * sampling_interval_ns / 1e6

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # --- Read 通道对比 ---
    ax1 = axes[0]
    color_a = FRAMEWORK_COLOR_CYCLE[0]
    color_b = FRAMEWORK_COLOR_CYCLE[1]

    ax1.plot(t1, op1_data[:, 0], label=f'{op1_name} Read', color=color_a, linewidth=1.6)
    ax1.plot(t2, op2_data[:, 0], label=f'{op2_name} Read', color=color_b, linestyle='--', linewidth=1.6)
    ax1.set_title("Comparison: Read Channel")
    ax1.set_ylabel("Throughput (%)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Write 通道对比 ---
    ax2 = axes[1]
    ax2.plot(t1, op1_data[:, 1], label=f'{op1_name} Write', color=color_a, linewidth=1.6)
    ax2.plot(t2, op2_data[:, 1], label=f'{op2_name} Write', color=color_b, linestyle='--', linewidth=1.6)
    ax2.set_title("Comparison: Write Channel")
    ax2.set_ylabel("Throughput (%)")
    ax2.set_xlabel("Time (ms)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    # plt.show()


# def compare_operator_physical_across_frameworks(dataset, operator_name, frameworks,
#                                                 sampling_interval_ns=CONFIG['TARGET_SAMPLING_INTERVAL'],
#                                                 save_path=None):
#     """按照单算子物理波形风格，逐框架堆叠展示 throughput 曲线。"""
#     available = []
#     for fw in frameworks:
#         key = f"{fw}_{operator_name}"
#         entry = dataset.get(key)
#         phys = entry.get('physical') if entry else None
#         if phys is None:
#             print(f"[Info] Skip missing physical data: {key}")
#             continue
#         available.append((fw, phys))

#     if not available:
#         print(f"[Warning] No physical data available for operator: {operator_name}")
#         return None

#     rows = len(available)
#     fig, axes = plt.subplots(rows, 1, figsize=(12, 3.2 * rows), sharex=False)
#     if rows == 1:
#         axes = [axes]

#     for idx, (fw, phys) in enumerate(available):
#         ax = axes[idx]
#         time_axis = np.arange(len(phys)) * sampling_interval_ns / 1e6

#         ax.fill_between(
#             time_axis,
#             phys[:, 0],
#             color=PLOT_COLORS['read_fill'],
#             alpha=0.35,
#             label='Read Area'
#         )
#         ax.plot(
#             time_axis,
#             phys[:, 0],
#             color=PLOT_COLORS['read_line'],
#             linewidth=1.6,
#             label='Read Peak'
#         )

#         ax.fill_between(
#             time_axis,
#             phys[:, 1],
#             color=PLOT_COLORS['write_fill'],
#             alpha=0.35,
#             label='Write Area'
#         )
#         ax.plot(
#             time_axis,
#             phys[:, 1],
#             color=PLOT_COLORS['write_line'],
#             linewidth=1.6,
#             label='Write Peak'
#         )

#         ax.set_ylabel("Throughput (%)", fontsize=16)
#         ax.set_ylim(bottom=0)
#         ax.grid(True, linestyle='--', alpha=0.4)
#         title_fw = fw.upper() if fw else fw
#         if title_fw == 'PYTORCH':
#             title_fw = 'PyTorch'
#         elif 'TENSORRT' in title_fw:
#             title_fw = 'TensorRT'
#         else:
#             title_fw = 'TVM'
#         ax.set_title(f"{title_fw}", fontsize=16)
#         ax.tick_params(axis='x', which='both', labelbottom=False)
#         # ax.set_xlabel("Time (ms)")
#         if idx == 0:
#             ax.legend(loc='upper right', frameon=False)

#     # fig.suptitle(f"{operator_name} Physical Across Frameworks", fontsize=16, y=0.99)
#     fig.tight_layout(rect=[0, 0, 1, 0.97])
#     if save_path:
#         fig.savefig(save_path, dpi=300, bbox_inches="tight")

#     return fig

def compare_operator_physical_across_frameworks(dataset, operator_name, frameworks,
                                                sampling_interval_ns=CONFIG['TARGET_SAMPLING_INTERVAL'],
                                                save_path=None):
    """横向对比单算子物理波形，适合作为双栏论文跨栏图片。"""
    # subtitle_map = {
    #     'pytorch': 'smooth plateau',
    #     'tensorrt': 'periodic burst groups',
    #     'tvm': 'flat read plateau + sparse writes'
    # }

    # def get_framework_subtitle(framework_name):
    #     fw = (framework_name or '').lower()
    #     if 'pytorch' in fw:
    #         return subtitle_map['pytorch']
    #     if 'tensorrt' in fw:
    #         return subtitle_map['tensorrt']
    #     if 'tvm' in fw:
    #         return subtitle_map['tvm']
    #     return framework_name

    available = []
    for fw in frameworks:
        key = f"{fw}_{operator_name}"
        entry = dataset.get(key)
        phys = entry.get('physical') if entry else None
        if phys is None:
            print(f"[Info] Skip missing physical data: {key}")
            continue
        available.append((fw, phys))

    if not available:
        print(f"[Warning] No physical data available for operator: {operator_name}")
        return None

    cols = len(available)

    # 适当加宽，适合双栏跨栏排版
    fig_width = max(8.4, 6 * cols)
    # fig_height = 2.8
    fig_height = 2.8
    fig, axes = plt.subplots(1, cols, figsize=(fig_width, fig_height), sharex=False, sharey=False)

    if cols == 1:
        axes = [axes]

    legend_handles = None
    legend_labels = None

    for idx, (fw, phys) in enumerate(available):
        ax = axes[idx]
        time_axis = np.arange(len(phys)) * sampling_interval_ns / 1e6

        read_fill = ax.fill_between(
            time_axis,
            phys[:, 0],
            color=PLOT_COLORS['read_fill'],
            alpha=0.35,
            label='Read Area'
        )
        read_line, = ax.plot(
            time_axis,
            phys[:, 0],
            color=PLOT_COLORS['read_line'],
            linewidth=1.6,
            label='Read Peak'
        )

        write_fill = ax.fill_between(
            time_axis,
            phys[:, 1],
            color=PLOT_COLORS['write_fill'],
            alpha=0.35,
            label='Write Area'
        )
        write_line, = ax.plot(
            time_axis,
            phys[:, 1],
            color=PLOT_COLORS['write_line'],
            linewidth=1.6,
            label='Write Peak'
        )

        if legend_handles is None:
            legend_handles = [read_fill, read_line, write_fill, write_line]
            legend_labels = ['Read Area', 'Read Peak', 'Write Area', 'Write Peak']

        if idx == 0:
            ax.set_ylabel("Throughput(%)", fontsize=20)
        else:
            ax.set_ylabel("")
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle='--', alpha=0.4)

        # title_fw = fw.upper() if fw else fw
        # if title_fw == 'PYTORCH':
        #     title_fw = 'PyTorch'
        # elif 'TENSORRT' in title_fw:
        #     title_fw = 'TensorRT'
        # else:
        #     title_fw = 'TVM'

        # ax.set_title(title_fw, fontsize=14, pad=4)
        # ax.text(
        #     0.5,
        #     -0.06,
        #     title_fw,
        #     transform=ax.transAxes,
        #     ha='center',
        #     va='top',
        #     fontsize=14
        # )


        # subtitle = get_framework_subtitle(fw)
        # ax.text(
        #     0.5,
        #     -0.06,
        #     subtitle,
        #     transform=ax.transAxes,
        #     ha='center',
        #     va='top',
        #     fontsize=12
        # )

        # 不显示 x 轴 title、刻度和刻度文字
        ax.set_xlabel("")
        ax.set_xticks([])
        ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            ncol=4,
            frameon=False,
            bbox_to_anchor=(0.5, 1.10),
            fontsize=20
        )

    fig.tight_layout(rect=[0, 0, 1, 0.88])
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def compare_operator_physical_across_frameworks_vertical(dataset, operator_name, frameworks,
                                                         sampling_interval_ns=CONFIG['TARGET_SAMPLING_INTERVAL'],
                                                         save_path=None):
    """竖向对比单算子物理波形，适合作为双栏论文单栏图片。"""
    available = []
    for fw in frameworks:
        key = f"{fw}_{operator_name}"
        entry = dataset.get(key)
        phys = entry.get('physical') if entry else None
        if phys is None:
            print(f"[Info] Skip missing physical data: {key}")
            continue
        available.append((fw, phys))

    if not available:
        print(f"[Warning] No physical data available for operator: {operator_name}")
        return None

    rows = len(available)

    # ACM journal manuscript 单栏页面更适合“宽而扁”的纵向堆叠图
    fig_width = 8.0
    fig_height = max(4.2, 1.45 * rows + 0.9)
    ylabel_fontsize = 15
    tick_fontsize = 11
    panel_label_fontsize = 13
    legend_fontsize = 12
    left_margin = 0.10
    right_margin = 0.99
    legend_center_x = (left_margin + right_margin) / 2
    fig, axes = plt.subplots(rows, 1, figsize=(fig_width, fig_height), sharex=False, sharey=False)

    if rows == 1:
        axes = [axes]

    legend_handles = None
    legend_labels = None

    def _build_nice_yticks(peak_value):
        """为单个子图生成更易读的独立 y 轴刻度。"""
        if peak_value <= 0:
            return np.array([0, 1])

        magnitude = 10 ** np.floor(np.log10(peak_value))
        base_steps = np.array([1.0, 2.0, 2.5, 5.0, 10.0])
        candidate_steps = []
        for scale in (magnitude / 10, magnitude, magnitude * 10):
            if scale <= 0:
                continue
            for base in base_steps:
                candidate_steps.append(base * scale)

        candidate_steps = sorted({step for step in candidate_steps if step > 0})
        best_ticks = None
        best_score = None

        for step in candidate_steps:
            intervals = int(np.ceil(peak_value / step))
            if intervals < 2 or intervals > 5:
                continue

            top_tick = step * intervals
            ticks = np.arange(0, top_tick + step * 0.5, step)
            headroom = (top_tick - peak_value) / peak_value
            interval_penalty = abs(intervals - 4) * 0.08
            score = headroom + interval_penalty

            if best_score is None or score < best_score:
                best_score = score
                best_ticks = ticks

        if best_ticks is None:
            step = candidate_steps[0]
            intervals = max(2, int(np.ceil(peak_value / step)))
            top_tick = step * intervals
            best_ticks = np.arange(0, top_tick + step * 0.5, step)

        return best_ticks

    for idx, (fw, phys) in enumerate(available):
        ax = axes[idx]
        time_axis = np.arange(len(phys)) * sampling_interval_ns / 1e6

        read_fill = ax.fill_between(
            time_axis,
            phys[:, 0],
            color=PLOT_COLORS['read_fill'],
            alpha=0.35,
            label='Read Area'
        )
        read_line, = ax.plot(
            time_axis,
            phys[:, 0],
            color=PLOT_COLORS['read_line'],
            linewidth=1.8,
            label='Read Peak'
        )

        write_fill = ax.fill_between(
            time_axis,
            phys[:, 1],
            color=PLOT_COLORS['write_fill'],
            alpha=0.35,
            label='Write Area'
        )
        write_line, = ax.plot(
            time_axis,
            phys[:, 1],
            color=PLOT_COLORS['write_line'],
            linewidth=1.8,
            label='Write Peak'
        )

        if legend_handles is None:
            legend_handles = [read_fill, read_line, write_fill, write_line]
            legend_labels = ['Read Area', 'Read Peak', 'Write Area', 'Write Peak']

        ax.set_ylabel("")
        local_peak = np.max(phys) if phys.size else 0
        capped_peak = min(local_peak, 100)
        y_ticks = _build_nice_yticks(capped_peak)
        y_ticks = y_ticks[y_ticks <= 100]
        if len(y_ticks) == 0:
            y_ticks = np.array([0, 100])
        ax.set_yticks(y_ticks)
        ax.set_ylim(0, min(100, y_ticks[-1]))
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.tick_params(axis='y', labelsize=tick_fontsize)

        title_fw = fw.upper() if fw else fw
        if title_fw == 'PYTORCH':
            title_fw = '(a) PyTorch'
        elif 'TENSORRT' in title_fw:
            title_fw = '(b) TensorRT'
        else:
            title_fw = '(c) TVM'

        ax.text(
            0.5,
            -0.18,
            title_fw,
            transform=ax.transAxes,
            ha='center',
            va='top',
            fontsize=panel_label_fontsize,
            clip_on=False
        )

        # 与横向版本保持一致：不显示 x 轴 title、刻度和刻度文字
        ax.set_xlabel("")
        ax.set_xticks([])
        ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

    if legend_handles and legend_labels:
        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            ncol=4,
            frameon=False,
            bbox_to_anchor=(legend_center_x, 0.995),
            fontsize=legend_fontsize
        )

    fig.supylabel("Throughput (%)", fontsize=ylabel_fontsize, x=0.012)
    fig.subplots_adjust(
        left=left_margin,
        right=right_margin,
        bottom=0.08,
        top=0.88,
        hspace=0.68
    )
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig

def visualize_operator_across_frameworks(dataset, operator_name, frameworks, output_dir,
                                         sampling_interval_ns=CONFIG['TARGET_SAMPLING_INTERVAL']):
    """先生成各框架单独的波形图，再合并到统一画布中。"""
    os.makedirs(output_dir, exist_ok=True)
    op_dir = os.path.join(output_dir, operator_name)
    os.makedirs(op_dir, exist_ok=True)

    available = []
    for fw in frameworks:
        key = f"{fw}_{operator_name}"
        data = dataset.get(key)
        if not data or data.get('physical') is None or data.get('normalized') is None:
            print(f"[Info] Skip missing data: {key}")
            continue
        indiv_path = os.path.join(op_dir, f"{fw}_single.svg")
        visualize_single_operator(
            data['physical'],
            data['normalized'],
            title=f"{fw} {operator_name}",
            sampling_interval_ns=sampling_interval_ns,
            save_path=indiv_path
        )
        available.append((fw, data['physical'], data['normalized']))

    if not available:
        print(f"[Warning] No frameworks available for operator: {operator_name}")
        return

    rows = len(available)
    fig, axes_grid = plt.subplots(rows, 2, figsize=(12, 4 * rows), sharex=False)
    if rows == 1:
        axes_grid = np.array([axes_grid])

    for idx, (fw, phys, norm) in enumerate(available):
        axes_pair = (axes_grid[idx, 0], axes_grid[idx, 1])
        visualize_single_operator(
            phys,
            norm,
            title=fw.upper(),
            sampling_interval_ns=sampling_interval_ns,
            axes=axes_pair
        )

    fig.suptitle(f"{operator_name} Across Frameworks", fontsize=18, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    combined_path = os.path.join(op_dir, f"{operator_name}_combined.svg")
    fig.savefig(combined_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined comparison to {combined_path}")

# --- 使用示例 ---
if __name__ == "__main__":
    # 1. 设置数据目录
    data_dir = MERGED_BASE_DIR
    
    # 2. 加载所有数据
    all_operators = load_dataset(data_dir)
    
    if not all_operators:
        print("未加载到任何数据，请检查路径。")
        exit()

    viz_dir = os.path.join("analysis_output", "figures", "show")
    os.makedirs(viz_dir, exist_ok=True)
    target_frameworks = sorted({v['framework'] for v in all_operators.values()})
    target_operators = [
        "adaptiveavgpool_AAP_MobileNetV2_Head",
        "adaptiveavgpool_AAP_ResNet_Head",
        "adaptiveavgpool_AlexNet_VGG_AdaAvg",
        "adaptiveavgpool_ResNet_MobileNet_AdaAvg",
        "batchnorm2d_BN_512_14x14",
        "batchnorm2d_BN_64_56x56",
        "batchnorm2d_BN_ResNet50_Large",
        "batchnorm2d_BN_ResNet_MobileNet_Small",
        "conv2d_AlexNet_Conv1",
        "conv2d_AlexNet_Conv2",
        "conv2d_Conv_1x1_512_14_to_2048",
        "conv2d_Conv_3x3_256_28",
        "conv2d_Conv_3x3_64_56",
        "conv2d_GoogleNet_ResNet_Conv1",
        "conv2d_MobileNetV2_Depthwise_Groups144",
        "conv2d_MobileNetV2_Depthwise_Groups32",
        "conv2d_ResNet_Bottleneck_Expansion",
        "conv2d_ShuffleNetV2_GroupConv_Groups116",
        "conv2d_SqueezeNet_Fire_Squeeze",
        "layernorm_LN_16x128x768",
        "layernorm_LN_32x128x768",
        "layernorm_LN_8x384x768",
        "linear_AlexNet_FC1",
        "linear_AlexNet_VGG_FC2",
        "linear_FC_BERT_DownProj",
        "linear_FC_BERT_UpProj",
        "linear_FC_ResNet_Head",
        "linear_GoogleNet_ShuffleNet_FC",
        "linear_MobileNetV2_FC",
        "linear_ResNet18_34_FC",
        "linear_VGG_FC1_Large",
        "pooling_AlexNet_MaxPool",
        "pooling_GoogleNet_MaxPool_Ceil",
        "pooling_MaxPool_256_28",
        "pooling_MaxPool_64_112",
        "pooling_ResNet_MaxPool_Pad1",
        "pooling_VGG_MaxPool",
        "softmax_SMX_BERT_Attn_128",
        "softmax_SMX_BERT_Attn_384",
        "softmax_SMX_ClsHead_32000"
    ]

    for op_name in target_operators:
        op_dir = os.path.join(viz_dir, op_name)
        os.makedirs(op_dir, exist_ok=True)

        # 逐框架/优化配置生成单算子物理波形图（svg）
        # for fw in target_frameworks:
        #     key = f"{fw}_{op_name}"
        #     data = all_operators.get(key)
        #     if not data or data.get('physical') is None or data.get('normalized') is None:
        #         print(f"[Info] Skip missing data: {key}")
        #         continue
        #     single_path = os.path.join(op_dir, f"{fw}_physical.svg")
        #     visualize_single_operator(
        #         data['physical'],
        #         data['normalized'],
        #         title=f"{fw} {op_name}",
        #         sampling_interval_ns=CONFIG['TARGET_SAMPLING_INTERVAL'],
        #         save_path=single_path
        #     )

        overlay_path = os.path.join(op_dir, "physical_overlay.svg")
        compare_operator_physical_across_frameworks(
            all_operators,
            operator_name=op_name,
            frameworks=target_frameworks,
            sampling_interval_ns=CONFIG['TARGET_SAMPLING_INTERVAL'],
            save_path=overlay_path
        )

        # compare_operator_physical_across_frameworks_vertical(
        #     all_operators,
        #     operator_name=op_name,
        #     frameworks=target_frameworks,
        #     sampling_interval_ns=CONFIG['TARGET_SAMPLING_INTERVAL'],
        #     save_path=overlay_path
        # )


        # visualize_operator_across_frameworks(
        #     all_operators,
        #     operator_name=op_name,
        #     frameworks=target_frameworks,
        #     output_dir=viz_dir
        # )
