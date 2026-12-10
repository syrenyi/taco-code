import os
import json
import sqlite3
import pandas as pd
from pathlib import Path
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(threadName)s - %(levelname)s - %(message)s')

# --- 全局路径和配置 ---
ROOT_DIR = Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / 'data'
# 注意sqlite的目录名称
SQLITE_BASE_DIR = DATA_DIR / 'sqlite'
CSV_BASE_DIR = DATA_DIR / 'csv'
CONFIG_FILE = ROOT_DIR / 'config.json'
DEFAULT_SQLITE_SUBDIR = 'reports_tvm_net_none'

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


def detect_network_from_name(source_name: str):
    """根据文件名称判断是否属于特定网络模型。"""
    lowered = (source_name or "").lower()
    for key, canonical in NETWORK_IDENTIFIER_MAP.items():
        if key in lowered:
            return canonical
    return None

def load_config():
    """从 config.json 加载配置"""
    logging.info(f"正在从 {CONFIG_FILE} 加载配置...")
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
        if 'max_workers' not in config or config['max_workers'] is None:
            config['max_workers'] = os.cpu_count() or 4
        logging.info(f"配置加载成功。将使用最多 {config['max_workers']} 个工作线程。")
        return config
    except FileNotFoundError:
        logging.error(f"错误: 配置文件 {CONFIG_FILE} 未找到。")
        exit(1)
    except json.JSONDecodeError:
        logging.error(f"错误: 配置文件 {CONFIG_FILE} 格式不正确。")
        exit(1)

def setup_directories():
    """确保输出目录存在"""
    logging.info(f"正在检查并创建输出基础目录: {CSV_BASE_DIR}")
    CSV_BASE_DIR.mkdir(parents=True, exist_ok=True)
    logging.info("输出基础目录已准备就绪。")


def _normalize_directory_list(raw_value):
    """将配置值规范化为列表。"""
    if raw_value is None:
        return [DEFAULT_SQLITE_SUBDIR]
    if isinstance(raw_value, str):
        return [raw_value]
    try:
        values = list(raw_value)
        return values or [DEFAULT_SQLITE_SUBDIR]
    except TypeError:
        return [DEFAULT_SQLITE_SUBDIR]


def _resolve_sqlite_directories(config):
    """基于配置计算需要处理的 SQLite 目录。"""
    directories = []
    for entry in _normalize_directory_list(config.get("sqlite_directories")):
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = SQLITE_BASE_DIR / entry
        directories.append(candidate)
    return directories


def _relative_to_base(path, base_dir):
    """返回 path 相对 base_dir 的子路径，无法计算时退回文件夹名。"""
    try:
        relative = path.relative_to(base_dir)
        return relative if str(relative) else Path('.')
    except ValueError:
        return Path(path.name)

def process_single_sqlite_file(sqlite_file, tables_to_export, output_dir):
    """从单个 .sqlite 文件导出所有指定的表到 .csv"""
    logging.info(f"开始处理数据库: {sqlite_file.name}")
    try:
        con = sqlite3.connect(f"file:{sqlite_file}?mode=ro", uri=True)
        cursor = con.cursor()
        
        # --- [核心优化] 步骤1: 根据 NVTX 事件确定精确时间范围（支持特殊事件名） ---
        nvtx_start_min, nvtx_end_max = None, None
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='NVTX_EVENTS';")
        if cursor.fetchone():
            # 决定需要查找的事件模式。默认使用 '*_main_loop_*'。
            patterns = ["%_main_loop_%"]
            fname_lower = sqlite_file.stem.lower()

            network_name = detect_network_from_name(sqlite_file.stem)
            if network_name:
                patterns.insert(0, f"{network_name}_tvm_run_%")
                # TensorRT 网络的 NVTX 标记为 {network}_trt_run_{idx} (idx: 0-99)，保留全部范围
                patterns.insert(1, f"{network_name}_trt_run_%")
                # PyTorch / 其他框架仍然沿用 {network}_run_{idx}
                patterns.insert(2, f"{network_name}_run_%")
                logging.info(f"  -> 检测到网络 '{network_name}'，将覆盖全部推理 NVTX 事件 (0-99)。")

            # 如果文件名提示这是 conv2d/linear/pooling 的情况，优先搜索对应的 tensorrt 主事件名
            # 例如: conv2d -> 'conv2d_main_tensorrt', linear -> 'linear_main_tensorrt', pooling -> 'pooling_main_tensorrt'
            if "conv2d" in fname_lower or "conv_" in fname_lower or "conv" in fname_lower:
                patterns.insert(0, "%conv2d_main_tensorrt%")
            if "linear" in fname_lower or "fc" in fname_lower or "fullyconnected" in fname_lower:
                patterns.insert(0, "%linear_main_tensorrt%")
            if "pool" in fname_lower or "pooling" in fname_lower:
                patterns.insert(0, "%pooling_main_tensorrt%")

            # 逐个尝试模式，找到第一个有数据的时间范围
            for p in patterns:
                time_range_query = "SELECT MIN(start), MAX(end) FROM NVTX_EVENTS WHERE text LIKE ?;"
                nvtx_start_min, nvtx_end_max = cursor.execute(time_range_query, (p,)).fetchone()
                if nvtx_start_min is not None and nvtx_end_max is not None:
                    logging.info(f"  -> 已根据事件模式 '{p}' 确定优化时间范围: [{nvtx_start_min}, {nvtx_end_max}]")
                    break
            else:
                logging.warning("  -> 未找到匹配的 NVTX 事件, 无法进行时间过滤优化。")

        # 步骤2: 遍历并导出表
        for table_name, columns in tables_to_export.items():
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", (table_name,))
            if cursor.fetchone() is None:
                logging.warning(f"表 '{table_name}' 在 {sqlite_file.name} 中不存在，跳过。")
                continue

            query_params = None
            # 时间过滤优化只对 SOC_METRICS 表有效，且必须成功获取到时间范围
            can_optimize = (
                table_name == "SOC_METRICS" and 
                nvtx_start_min is not None and 
                nvtx_end_max is not None and
                columns and "rawTimestamp" in columns
            )
            
            if can_optimize:
                logging.info(f"  -> 对 '{table_name}' 应用精确的时间过滤优化。")
                cols_str = ', '.join([f'"{c}"' for c in columns])
                query = f'SELECT {cols_str} FROM "{table_name}" WHERE rawTimestamp >= ? AND rawTimestamp <= ?'
                query_params = (nvtx_start_min, nvtx_end_max)
            else:
                if table_name == "SOC_METRICS":
                    logging.warning(f"  -> 无法对 '{table_name}' 进行时间过滤优化，将导出该表所有数据。")
                cols_str = ', '.join([f'"{c}"' for c in columns]) if columns else '*'
                query = f'SELECT {cols_str} FROM "{table_name}"'
            
            df = pd.read_sql_query(query, con, params=query_params or {})
            output_csv_path = output_dir / f"{sqlite_file.stem}_{table_name}.csv"
            df.to_csv(output_csv_path, index=False, encoding='utf-8')
            logging.info(f"  -> {sqlite_file.name}: 成功导出 {df.shape[0]} 行到 {output_csv_path}")

    except Exception as e:
        logging.error(f"处理文件 {sqlite_file.name} 时发生未知错误: {e}", exc_info=True)
    finally:
        if 'con' in locals() and con:
            con.close()

def export_sqlite_to_csv(config):
    """使用线程池并发地从 .sqlite 文件导出表到 .csv"""
    logging.info("--- 开始任务: 从 .sqlite 文件导出表到 .csv (多线程) ---")
    tables_to_export = config.get("tables_of_interest")
    max_workers = config.get("max_workers")

    if not tables_to_export:
        logging.warning("配置中未定义 'tables_of_interest'，跳过导出 CSV。")
        return
    sqlite_dirs = _resolve_sqlite_directories(config)
    jobs = []

    for sqlite_dir in sqlite_dirs:
        if not sqlite_dir.exists():
            logging.warning(f"目录 {sqlite_dir} 不存在，跳过。")
            continue

        relative_subdir = _relative_to_base(sqlite_dir, SQLITE_BASE_DIR)
        output_dir = CSV_BASE_DIR / relative_subdir
        output_dir.mkdir(parents=True, exist_ok=True)

        sqlite_files = list(sqlite_dir.glob('*.sqlite'))
        if not sqlite_files:
            logging.warning(f"在目录 {sqlite_dir} 中没有找到 .sqlite 文件。")
            continue

        logging.info(f"在 {sqlite_dir} 找到 {len(sqlite_files)} 个 .sqlite 文件，将导出到 {output_dir}。")
        for sqlite_file in sqlite_files:
            jobs.append((sqlite_file, output_dir))

    if not jobs:
        logging.warning("在所有配置的 SQLite 目录中没有找到可处理的文件。")
        return

    logging.info(f"找到 {len(jobs)} 个数据库文件，将使用最多 {max_workers} 个线程处理。")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_single_sqlite_file, sqlite_file, tables_to_export, target_dir)
            for sqlite_file, target_dir in jobs
        ]
        for future in as_completed(futures):
            if future.exception():
                logging.error(f"一个工作线程发生异常: {future.exception()}")

    logging.info("--- 任务完成 ---")

def main():
    """主函数，协调整个流程"""
    logging.info("========================================")
    logging.info("=   步骤 2: SQLite to CSV 提取器 (优化版)  =")
    logging.info("========================================")
    
    config = load_config()
    setup_directories()
    export_sqlite_to_csv(config)
    
    logging.info("========================================")
    logging.info("=            所有提取任务已完成          =")
    logging.info("========================================")

if __name__ == '__main__':
    main()