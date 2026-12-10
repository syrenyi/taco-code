import os
import json
import subprocess
from pathlib import Path
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- 日志配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(threadName)s - %(levelname)s - %(message)s')

# --- 全局路径和配置 ---
ROOT_DIR = Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / 'data'
NSYS_REP_BASE_DIR = DATA_DIR / 'nsys_rep'
SQLITE_BASE_DIR = DATA_DIR / 'sqlite'
CONFIG_FILE = ROOT_DIR / 'config.json'
DEFAULT_REPORT_SUBDIR = 'reports_tvm_net_none'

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
    logging.info(f"正在检查并创建输出基础目录: {SQLITE_BASE_DIR}")
    SQLITE_BASE_DIR.mkdir(parents=True, exist_ok=True)
    logging.info("输出基础目录已准备就绪。")


def _normalize_directory_list(raw_value):
    """将配置值规范化为列表。"""
    if raw_value is None:
        return [DEFAULT_REPORT_SUBDIR]
    if isinstance(raw_value, str):
        return [raw_value]
    try:
        values = list(raw_value)
        return values or [DEFAULT_REPORT_SUBDIR]
    except TypeError:
        return [DEFAULT_REPORT_SUBDIR]


def _resolve_report_directories(config):
    """基于配置计算需要处理的 NSYS 报告目录。"""
    directories = []
    for entry in _normalize_directory_list(config.get("nsys_rep_directories")):
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = NSYS_REP_BASE_DIR / entry
        directories.append(candidate)
    return directories


def _relative_to_base(path, base_dir):
    """返回 path 相对 base_dir 的子路径，无法计算时退回文件夹名。"""
    try:
        relative = path.relative_to(base_dir)
        return relative if str(relative) else Path('.')
    except ValueError:
        return Path(path.name)

def process_single_nsys_file(nsys_file, output_sqlite_path, nsys_exec):
    """处理单个 .nsys-rep 文件的转换任务"""
    logging.info(f"开始处理: {nsys_file} -> {output_sqlite_path}")
    
    command = [
        nsys_exec, 'export',
        '--force-overwrite', 'true',
        '--ts-normalize', 'true',
        '--type', 'sqlite',
        '--output', str(output_sqlite_path),
        str(nsys_file)
    ]
    
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        return f"成功导出 {output_sqlite_path}。"
    except FileNotFoundError:
        return f"错误: 命令 '{nsys_exec}' 未找到。请检查配置。"
    except subprocess.CalledProcessError as e:
        return f"导出 {nsys_file} 时发生错误: {e.stderr}"

def convert_nsys_to_sqlite(config):
    """使用线程池并发转换 .nsys-rep 文件到 .sqlite"""
    logging.info("--- 开始任务: 转换 .nsys-rep 文件到 .sqlite (多线程) ---")
    nsys_exec = config.get("nsys_executable_path", "nsys")
    max_workers = config.get("max_workers")
    report_dirs = _resolve_report_directories(config)
    jobs = []

    for report_dir in report_dirs:
        if not report_dir.exists():
            logging.warning(f"目录 {report_dir} 不存在，跳过。")
            continue

        relative_subdir = _relative_to_base(report_dir, NSYS_REP_BASE_DIR)
        output_dir = SQLITE_BASE_DIR / relative_subdir
        output_dir.mkdir(parents=True, exist_ok=True)

        nsys_rep_files = list(report_dir.glob('*.nsys-rep'))
        if not nsys_rep_files:
            logging.warning(f"在目录 {report_dir} 中没有找到 .nsys-rep 文件。")
            continue

        logging.info(f"在 {report_dir} 找到 {len(nsys_rep_files)} 个 .nsys-rep 文件，将输出到 {output_dir}。")
        for nsys_file in nsys_rep_files:
            output_sqlite_path = output_dir / nsys_file.with_suffix('.sqlite').name
            jobs.append((nsys_file, output_sqlite_path))

    if not jobs:
        logging.warning("在所有配置的目录中都没有找到 .nsys-rep 文件。")
        return

    logging.info(f"找到 {len(jobs)} 个转换任务，将使用最多 {max_workers} 个线程处理。")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_nsys_file, src, dst, nsys_exec): (src, dst)
            for src, dst in jobs
        }
        for future in as_completed(futures):
            result_message = future.result()
            if "错误" in result_message:
                logging.error(result_message)
            else:
                logging.info(result_message)

    logging.info("--- 任务完成 ---")

def main():
    """主函数，协调整个流程"""
    logging.info("========================================")
    logging.info("=  步骤 1: Nsys-rep to SQLite 转换器   =")
    logging.info("========================================")
    
    config = load_config()
    setup_directories()
    convert_nsys_to_sqlite(config)
    
    logging.info("========================================")
    logging.info("=            所有转换任务已完成          =")
    logging.info("========================================")

if __name__ == '__main__':
    main()