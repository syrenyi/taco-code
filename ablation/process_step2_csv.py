#!/usr/bin/env python3
"""步骤 2（适配版）：sqlite -> 三个 CSV（与 参考代码/process_step2 输出契约一致）。

本脚本从GENERIC_EVENTS 抽取并生成参考 step3 期望的三张 CSV：

  {prefix}_SOC_METRICS.csv            rawTimestamp, metricId, value（长表）
  {prefix}_NVTX_EVENTS.csv            text, start, end（推理区间）
  {prefix}_TARGET_INFO_SOC_METRICS.csv metricId, metricName（0=Read,1=Write，
                                      与 dram.config 声明顺序一致）

metricId 0/1 的映射沿用参考 step3 的 INTERESTED_METRIC_IDS=[0,1] 语义。
时间过滤：参考版用 NVTX [min(start), max(end)] 窗口；这里更严格地只保留
落在任一 "{model}_{config}_run_{i}" 推理区间内的样本（区间联合过滤），
输出行数更少且语义相同。若遇到旧版 SOC_METRICS 数据则走参考版原逻辑。
"""

import json
import logging
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(threadName)s - %(levelname)s - %(message)s')

ROOT_DIR = Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / 'data'
SQLITE_BASE_DIR = DATA_DIR / 'sqlite'
CSV_BASE_DIR = DATA_DIR / 'csv'
CONFIG_FILE = ROOT_DIR / 'config.json'

RUN_RANGE_PATTERN = '%_run_%'   # runner 的 NVTX: {model}_{config}_run_{i}

# 指标名 -> metricId（4 指标集 dram_cpu.config：总量 0/1 + CPU 来源 2/3；
# 2 指标集（原 dram.config）只产生 0/1）
KNOWN_METRICS = {
    'DRAM Read Throughput': 0,
    'DRAM Write Throughput': 1,
    'CPU Read Throughput': 2,
    'CPU Write Throughput': 3,
}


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


def _resolve_directories(config, key, base):
    out = []
    for entry in _normalize_directory_list(config.get(key)):
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = base / entry
        out.append(candidate)
    return out


def _relative_to_base(path, base_dir):
    try:
        relative = path.relative_to(base_dir)
        return relative if str(relative) else Path('.')
    except ValueError:
        return Path(path.name)


def _drum_metric_fields(con):
    """GENERIC_EVENT_TYPE_FIELDS -> {(typeId, fieldIdx): metricName}。

    字段名通过 StringIds 解析（本机列名 fieldNameId）；识别 KNOWN_METRICS
    里的已知指标名（'XXX Throughput [Throughput %]' 去掉方括号后缀匹配）。
    """
    strings = dict(con.execute("SELECT id, value FROM StringIds").fetchall())
    fields = {}
    cols = [d[1] for d in con.execute(
        "PRAGMA table_info(GENERIC_EVENT_TYPE_FIELDS)")]
    if 'typeId' not in cols or 'fieldIdx' not in cols:
        return fields
    name_col = 'fieldNameId' if 'fieldNameId' in cols else None
    if name_col is None:
        return fields
    df = pd.read_sql(
        f"SELECT typeId, fieldIdx, {name_col} FROM GENERIC_EVENT_TYPE_FIELDS",
        con)
    for _, row in df.iterrows():
        raw = strings.get(int(row[name_col])) if not pd.isna(row[name_col]) \
            else None
        if not raw:
            continue
        base = raw.split(' [')[0].strip()
        if base in KNOWN_METRICS:
            fields[(row['typeId'], row['fieldIdx'])] = base
    return fields


def extract_legacy(con, sqlite_file, output_dir):
    """旧版 SOC_METRICS 表（如遇到旧数据）：直接整表导出。"""
    for table, cols in (("SOC_METRICS", ["rawTimestamp", "metricId", "value"]),
                        ("NVTX_EVENTS", ["text", "start", "end"]),
                        ("TARGET_INFO_SOC_METRICS", ["metricId", "metricName"])):
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table,)).fetchone()
        if not exists:
            logging.warning(f"  -> 表 {table} 不存在，跳过。")
            continue
        df = pd.read_sql(f"SELECT {', '.join(cols)} FROM {table}", con)
        out = output_dir / f"{sqlite_file.stem}_{table}.csv"
        df.to_csv(out, index=False)
        logging.info(f"  -> {out.name}: {len(df)} 行（legacy 路径）")


def process_single_sqlite_file(sqlite_file, output_dir):
    logging.info(f"开始处理数据库: {sqlite_file.name}")
    con = sqlite3.connect(f"file:{sqlite_file}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        if 'GENERIC_EVENTS' not in tables or \
                'GENERIC_EVENT_DATA' not in tables:
            if 'SOC_METRICS' in tables:
                extract_legacy(con, sqlite_file, output_dir)
                return
            logging.warning(f"  -> {sqlite_file.name}: 无 soc-metrics 数据，跳过")
            return

        # 1. 推理 NVTX 区间（runner: {model}_{config}_run_{i}）
        nvtx = pd.read_sql_query(
            "SELECT text, start, end FROM NVTX_EVENTS "
            "WHERE text LIKE ? AND start IS NOT NULL AND end IS NOT NULL",
            con, params=(RUN_RANGE_PATTERN,))
        if nvtx.empty:
            logging.warning(f"  -> {sqlite_file.name}: 未找到 '_run_' NVTX 区间！")
            nvtx.to_csv(output_dir / f"{sqlite_file.stem}_NVTX_EVENTS.csv",
                        index=False)
            return
        nvtx = nvtx.sort_values('start').reset_index(drop=True)
        nvtx.to_csv(output_dir / f"{sqlite_file.stem}_NVTX_EVENTS.csv",
                    index=False)

        # 2. 指标字段映射 (typeId, fieldIdx) -> metricId
        fields = _drum_metric_fields(con)
        if not fields:
            logging.error(f"  -> {sqlite_file.name}: 未找到 DRAM 指标字段定义")
            return
        fid = {}
        names = {}
        for (type_id, field_idx), name in fields.items():
            mid = KNOWN_METRICS[name]
            fid[(type_id, field_idx)] = mid
            names[mid] = name
        pd.DataFrame({"metricId": sorted(names),
                      "metricName": [names[m] for m in sorted(names)]}
                     ).to_csv(
            output_dir / f"{sqlite_file.stem}_TARGET_INFO_SOC_METRICS.csv",
            index=False)

        # 3. SQL 端区间过滤 + JOIN，分块流式写 CSV（内存有界：
        #    大文件如 nokernelsel 有 ~千万事件，不能整体载入 pandas）
        where = " OR ".join(
            f"(e.rawTimestamp >= {int(s)} AND e.rawTimestamp <= {int(t)})"
            for s, t in zip(nvtx['start'], nvtx['end']))
        cases = " ".join(
            f"WHEN e.typeId = {tid} AND d.fieldIdx = {fidx} THEN {mid} "
            for (tid, fidx), mid in fid.items())
        query = (
            "SELECT e.rawTimestamp AS rawTimestamp, "
            f"CASE {cases} END AS metricId, "
            "COALESCE(d.uintVal, d.floatVal, d.doubleVal) AS value "
            "FROM GENERIC_EVENTS e "
            "JOIN GENERIC_EVENT_DATA d ON d.genericEventId = e.genericEventId "
            f"WHERE ({where})")
        out_path = output_dir / f"{sqlite_file.stem}_SOC_METRICS.csv"
        total = 0
        with open(out_path, "w") as fout:
            for chunk in pd.read_sql_query(query, con, chunksize=2_000_000):
                chunk = chunk[chunk.metricId.notna()]
                chunk.to_csv(fout, index=False, header=(total == 0))
                total += len(chunk)
        logging.info(f"  -> SOC_METRICS.csv: {total} 行（区间联合过滤后，"
                     f"{len(nvtx)} 个推理区间）")
    except Exception as e:  # noqa: BLE001
        logging.error(f"处理 {sqlite_file.name} 失败: {e}", exc_info=True)
    finally:
        con.close()


def main():
    logging.info("= 步骤2（GENERIC_EVENTS 适配版）: sqlite -> CSV =")
    config = load_config()
    CSV_BASE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sqlite_dir in _resolve_directories(config, 'sqlite_directories',
                                           SQLITE_BASE_DIR):
        if not sqlite_dir.exists():
            logging.warning(f"目录 {sqlite_dir} 不存在，跳过。")
            continue
        rel = _relative_to_base(sqlite_dir, SQLITE_BASE_DIR)
        out_dir = CSV_BASE_DIR / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in sqlite_dir.glob('*.sqlite'):
            jobs.append((f, out_dir))
    if not jobs:
        logging.warning("没有找到可处理的 sqlite 文件。")
        return
    logging.info(f"{len(jobs)} 个数据库待处理。")
    with ThreadPoolExecutor(max_workers=config['max_workers']) as ex:
        futs = [ex.submit(process_single_sqlite_file, src, dst)
                for src, dst in jobs]
        for fut in as_completed(futs):
            if fut.exception():
                logging.error(f"工作线程异常: {fut.exception()}")
    logging.info("= 步骤2 完成 =")


if __name__ == '__main__':
    main()
