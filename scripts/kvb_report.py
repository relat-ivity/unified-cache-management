"""Compare R5 across two runs using the four paths below by default.

python scripts/kvb_report.py
python scripts/kvb_report.py --compare-r5 baseline.jsonl candidate.jsonl
python scripts/kvb_report.py vllm_kvb.log --predictions results.jsonl
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path


# 直接运行时比较 A、B 两轮的 Request 5。路径相对于运行命令的目录。
LOG_A = Path("vllm_kvb_a.log")
JSONL_A = Path("kvb_a.jsonl")
LOG_B = Path("vllm_kvb_b.log")
JSONL_B = Path("kvb_b.jsonl")
R5_CSV = Path("kvb_r5_compare.csv")

# 显式指定单份日志或 --predictions 时保留 R3 与 R5 的对比。
DEFAULT_LOG = Path("vllm_kvb.log")
DEFAULT_CSV = Path("kvb_report.csv")
GROUP_SIZE = 5
STAGES = (
    "ttft", "load", "denoise", "rope", "fa_pack", "fa_core", "fa_proj",
    "fa_compute", "gdn_core", "gdn_pack", "save", "write_wait", "prefix_io", "kvb",
)
TIMES = {stage + "_ms": stage for stage in STAGES}
SAVINGS = {
    "r3_ttft_ms": "R3_TTFT", "r5_ttft_ms": "R5_TTFT",
    "fa_saved_ms": "FA_saved", "gdn_saved_ms": "GDN_saved", "compute_saved_ms": "compute_saved",
    "kvb_extra_ms": "KVB_extra", "prefix_io_extra_ms": "prefix_extra", "cache_extra_ms": "cache_extra",
    "stage_net_ms": "stage_net", "ttft_saved_ms": "TTFT_saved", "ttft_saved_pct": "saved%",
}
TOKENS = {
    "prompt_tokens": "prompt", "prefix_tokens": "prefix", "new_tokens": "new",
    "matched_tokens": "matched", "planned_recompute": "planned",
    "fa_reused_tokens": "FA_KV", "gdn_reused_tokens": "GDN",
    "kvb_reused_tokens": "both", "reuse_pct": "reuse%",
}
FIELDS = {**TOKENS, **TIMES}
OP_FIELD = re.compile(r"op_(?:fa|gdn|kvb)_\w+_(?:ms|calls)")
PREFIX = re.compile(r"request_id:\s*([^,\s]+),\s*total_lcm_blocks:\s*\d+,\s*"
                    r"hit hbm:\s*(\d+),\s*hit external:\s*(\d+),\s*total_tokens:\s*(\d+)")
SUMMARY = re.compile(r"\bKVB REUSE request=(\S+)\s+(.*)")
PAIR = re.compile(r"\b(\w+)=([^\s]+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def warn(message):
    print(message, file=sys.stderr)


def number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def read_predictions(path):
    with path.open(encoding="utf-8-sig") as source:
        if path.suffix.lower() == ".csv":
            records = list(csv.DictReader(source))
        else:
            data = source.read().lstrip()
            records = json.loads(data) if data.startswith("[") else [
                json.loads(line) for line in data.splitlines() if line.strip()
            ]
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise ValueError("评测结果应为 JSONL、JSON 对象数组或 CSV，每个请求一条记录。")
    return records


def duration_ms(record, field, unit="s"):
    ms = number(record.get(field + "_ms"))
    if ms is None:
        raw = number(record.get(field))
        if raw is not None:
            ms = raw * (1000 if unit == "s" else 1)
    return ms if ms is not None and ms >= 0 else None


def match_requests(rows, records):
    """Return server rows in client file order, keeping holes for missing summaries."""
    by_id = {row["request"]: row for row in rows if row}
    # vLLM may append a random eight-hex-digit suffix to the public chat completion ID.
    aliases = {}
    for rid, row in by_id.items():
        short = re.sub(r"-[0-9a-fA-F]{8}$", "", rid)
        if short != rid:
            aliases[short] = None if short in aliases else row

    def client_id(record):
        rid = record.get("request_id")
        if not rid and str(record.get("id", "")).startswith("chatcmpl-"):
            rid = record["id"]
        return str(rid) if rid else None

    keyed = any(client_id(r) for r in records)
    cases = all(re.fullmatch(r"case_\d+", str(r.get("id", ""))) for r in records)
    if not keyed and not cases:
        if len(records) != len(rows):
            raise ValueError("评测结果没有请求 ID，且条数与日志不一致，无法按顺序对齐。")
        warn("评测结果没有请求 ID，按完整五请求序列的行号对齐。")
    used, matched = set(), []
    for index, record in enumerate(records):
        if keyed:
            rid = client_id(record)
            row = by_id.get(rid) or aliases.get(rid)
        elif cases:
            case = int(record["id"][5:])
            row = rows[case] if case < len(rows) else None
        else:
            row = rows[index]
        matched.append(row)
        if row is None:
            continue
        if row["request"] in used:
            raise ValueError(f"重复匹配请求 {row['request']}")
        used.add(row["request"])
    if not used:
        raise ValueError("没有匹配的请求 ID，请确认客户端结果和服务端日志来自同一轮。")
    if len(used) < len(by_id):
        warn(f"客户端匹配 {len(used)}/{len(by_id)} 个服务端请求。")
    return matched


def attach_ttft(rows, path, unit):
    """Use the streaming client's clock. The connector finishes before the first token reaches it."""
    records = read_predictions(path)
    for record, row in zip(records, match_requests(rows, records)):
        if row is not None:
            row["ttft_ms"] = duration_ms(record, "ttft", unit)


def total(*values):
    return sum(values) if None not in values else None


def cache_cost(row):
    # write_wait is a subset of load/save. Compute stages exclude packing.
    return total(*(row[k + "_ms"] for k in ("load", "denoise", "rope", "fa_pack", "gdn_pack", "save")))


def subtract(left, right):
    return left - right if left is not None and right is not None else None


def read_requests(lines, block_size):
    # Reserve a slot at lookup time so a lost summary cannot shift later groups.
    requests = {}
    for line in lines:
        line = ANSI.sub("", line)
        if match := PREFIX.search(line):
            rid, hbm, external, prompt = match.groups()
            request = requests.setdefault(rid, {})
            request["lookup"] = (int(prompt), (int(hbm) + int(external)) * block_size)
        elif match := SUMMARY.search(line):
            rid, payload = match.groups()
            values = dict(PAIR.findall(payload))
            if "matched_tokens" not in values:
                continue  # Ignore older per-forward fa_blocks/mamba_blocks messages.
            request = requests.setdefault(rid, {})
            if "summary" in request and request["summary"] != values:
                raise ValueError(f"同一个请求出现不同汇总，请分开处理不同轮次的日志。request={rid}")
            request["summary"] = values
    rows = []
    for rid, request in requests.items():
        values = request.get("summary")
        if not values:
            rows.append(None)
            continue
        row = {key: number(values.get(key)) for key in FIELDS}
        row.update({k: number(v) for k, v in values.items() if OP_FIELD.fullmatch(k)})
        row["operator_timing"] = values.get("operator_timing") == "1"
        row["request"] = rid
        row["shared"] = values.get("shared_batch") == "1"
        if row["fa_compute_ms"] is None:
            row["fa_compute_ms"] = total(row["fa_core_ms"], row["fa_proj_ms"])
        row["kvb_ms"] = subtract(cache_cost(row), row["prefix_io_ms"])
        if row["new_tokens"] is None and "lookup" in request:
            prompt, prefix = request["lookup"]
            prefix = max(prefix, int(values.get("end_tokens", 0)))
            row.update(prompt_tokens=prompt, prefix_tokens=prefix, new_tokens=max(0, prompt - prefix))
        new, reused = row["new_tokens"], row["kvb_reused_tokens"]
        if new and reused is not None:
            if not 0 <= reused <= new:
                raise ValueError(f"复用数超出新增 token 范围。request={rid}")
            row["reuse_pct"] = 100 * reused / new
        rows.append(row)
    return rows


def savings(a, b):
    """Positive savings favour R5. Positive extra costs favour R3."""
    fa = subtract(a["fa_compute_ms"], b["fa_compute_ms"])
    gdn = subtract(a["gdn_core_ms"], b["gdn_core_ms"])
    compute = total(fa, gdn)
    kvb = subtract(b["kvb_ms"], a["kvb_ms"])
    prefix = subtract(b["prefix_io_ms"], a["prefix_io_ms"])
    cache = subtract(cache_cost(b), cache_cost(a))
    actual = subtract(a["ttft_ms"], b["ttft_ms"])
    return {
        "r3_ttft_ms": a["ttft_ms"], "r5_ttft_ms": b["ttft_ms"],
        "fa_saved_ms": fa, "gdn_saved_ms": gdn, "compute_saved_ms": compute,
        "kvb_extra_ms": kvb, "prefix_io_extra_ms": prefix,
        "cache_extra_ms": cache, "stage_net_ms": subtract(compute, cache),
        "ttft_saved_ms": actual,
        "ttft_saved_pct": 100 * actual / a["ttft_ms"] if a["ttft_ms"] and actual is not None else None,
    }


def compare(rows):
    pairs = []
    for start in range(0, len(rows), GROUP_SIZE):
        group = start // GROUP_SIZE + 1
        batch = rows[start:start + GROUP_SIZE]
        if len(batch) < GROUP_SIZE or not batch[2] or not batch[4]:
            warn(f"跳过第 {group} 组，组不完整或缺少 R3/R5 汇总。")
            continue
        pairs.append((group, batch[2], batch[4]))
    if not pairs:
        raise ValueError("未找到完整的五请求分组，请检查日志和起始位置。")
    return compare_pairs(pairs)


def compare_pairs(pairs, labels=("R3", "R5", "R5-R3")):
    if any(row["shared"] for _, a, b in pairs for row in (a, b)):
        warn("有共享 batch，耗时包含同批次其他请求的执行时间。")
    # Use the same valid pairs for both means of each metric.
    operators = sorted({k for _, a, b in pairs for row in (a, b) for k in row if OP_FIELD.fullmatch(k)})
    # KVB-only operations do not run on a cold R3. Keep unprofiled logs and
    # unavailable event timestamps distinct from measured zero invocations.
    for _, a, b in pairs:
        for row in (a, b):
            if row.get("operator_timing"):
                for name in operators:
                    if name.startswith("op_kvb_"):
                        row.setdefault(name, 0)
    fields = [*FIELDS, *operators]
    means = [{}, {}]
    incomplete = {}
    for key in fields:
        valid = [(a[key], b[key]) for _, a, b in pairs if a.get(key) is not None and b.get(key) is not None]
        if len(valid) < len(pairs):
            incomplete.setdefault(len(valid), []).append(key)
        for i in (0, 1):
            means[i][key] = statistics.mean(pair[i] for pair in valid) if valid else None
    for count, keys in incomplete.items():
        warn(f"{', '.join(keys)} 有效对数 {count}/{len(pairs)}，缺失值不计为 0。")
    if "fa_core_ms" in incomplete.get(0, []):
        warn("请确认已部署新版 Ascend 计时逻辑，并打开 kvb_stage_timing。")
    if "ttft_ms" in incomplete.get(0, []):
        warn("服务端汇总无法推算客户端 TTFT，请检查客户端评测文件及其中的 ttft 字段。")
    if "prefix_io_ms" in incomplete.get(0, []):
        warn("缺少 prefix_io_ms，无法从缓存耗时中分离普通前缀读写，KVB 开销留空。")
    result = []
    comparisons = []
    for label, a, b in [*pairs, ("AVG", *means)]:
        diff = {k: subtract(b.get(k), a.get(k)) for k in fields}
        saved = savings(a, b)
        if label != "AVG":
            comparisons.append(saved)
        else:
            # Different metrics can have different valid samples. Combine costs
            # within each group before averaging. TTFT means use paired rows.
            for key in ("compute_saved_ms", "cache_extra_ms", "stage_net_ms", "ttft_saved_pct"):
                valid = [item[key] for item in comparisons if item[key] is not None]
                saved[key] = statistics.mean(valid) if valid else None
        diff.update(saved)
        for kind, row in zip(labels, (a, b, diff)):
            result.append({"group": label, "row": kind, **row})
    return result


def print_table(rows, fields, label="group"):
    def fmt(row, key):
        value = row.get(key)
        if value is None:
            return "-"
        if key in TOKENS and key != "reuse_pct" and row["group"] != "AVG":
            return str(int(value))
        if key.startswith("op_"):
            return f"{value:.3f}"
        return f"{value:.2f}"

    table = [[label, "row", *fields.values()]]
    for row in rows:
        table.append([str(row["group"]), row["row"], *(fmt(row, key) for key in fields)])
    widths = [max(map(len, col)) for col in zip(*table)]
    for line in table:
        print("  ".join(cell.rjust(width) for cell, width in zip(line, widths)))


def r5_records(records, path, by_case, log, skip, block_size):
    # online_test_kvb.py numbers requests from zero, including R1 through R4.
    indices = range(len(records))
    if by_case:
        indices = []
        for line, record in enumerate(records, 1):
            match = re.fullmatch(r"case_(\d+)", str(record.get("id", "")))
            if not match:
                raise ValueError(f"{path} 第 {line} 条缺少有效的 case_N 编号，无法对齐。")
            indices.append(int(match[1]))
    matched = [None] * len(records)
    if log:
        with log.open(encoding="utf-8-sig", errors="replace") as source:
            requests = read_requests(source, block_size)[skip:]
        # The example client records case_N locally, not in the HTTP payload.
        # A missing lookup AND summary would shift every later positional match.
        if by_case and not any(r.get("request_id") for r in records):
            if len(requests) != max(indices) + 1:
                raise ValueError(f"{log} 有 {len(requests)} 个请求，与 {path} 的 case 编号范围不符，请检查预热和漏行。")
        matched = match_requests(requests, records)
    result = {}
    for index, record, server in zip(indices, records, matched):
        if (index + 1) % GROUP_SIZE:
            continue
        if index in result:
            raise ValueError(f"{path} 中的 R5 重复出现 case_{index}。")
        result[index] = record, server
    return result


def compare_r5(first, second, unit, logs=None, skip=0, block_size=1536):
    a, b = read_predictions(first), read_predictions(second)
    by_case = any(str(r.get("id", "")).startswith("case_") for records in (a, b) for r in records)
    if not by_case:
        if len(a) != len(b) or len(a) % GROUP_SIZE:
            raise ValueError("缺少 case_N 编号，按顺序对齐要求两份文件等长且每组 5 条完整。")
        warn("缺少 case_N 编号，按文件顺序比较每第 5 条，请确认两次运行的样本顺序相同。")
    log_a, log_b = logs or (None, None)
    left = r5_records(a, first, by_case, log_a, skip, block_size)
    right = r5_records(b, second, by_case, log_b, skip, block_size)
    for index in sorted(left.keys() ^ right.keys()):
        warn(f"{second if index in left else first} 缺少 case_{index}，跳过该组。")
    rows, pairs = [], []
    for index in sorted(left.keys() & right.keys()):
        (a, server_a), (b, server_b) = left[index], right[index]
        group = (index + 1) // GROUP_SIZE
        if logs and (server_a is None or server_b is None):
            warn(f"第 {group} 组缺少 R5 服务端汇总，跳过该组。")
            continue
        x, y = a.get("text"), b.get("text")
        valid = all(isinstance(t, str) and t.strip() for t in (x, y))
        row = {
            "group": group, "id": f"case_{index}" if by_case else "",
            "text_equal": x == y if valid else None, "a_text": x, "b_text": y,
        }
        for field in ("ttft", "total_time"):
            scale = unit if field == "ttft" else "s"
            before, after = duration_ms(a, field, scale), duration_ms(b, field, scale)
            saved = subtract(before, after)
            row[f"a_{field}_ms"] = before
            row[f"b_{field}_ms"] = after
            row[f"{field}_saved_ms"] = saved
            row[f"{field}_saved_pct"] = 100 * saved / before if before and saved is not None else None
        if logs:
            server_a["ttft_ms"], server_b["ttft_ms"] = row["a_ttft_ms"], row["b_ttft_ms"]
            pairs.append((row["id"] or group, server_a, server_b))
        rows.append(row)
    if not rows:
        raise ValueError("没有可配对的 R5 请求。")
    if pairs:
        add_r5_metrics(rows, pairs)
    return rows


def add_r5_metrics(rows, pairs):
    report = compare_pairs(pairs, ("A", "B", "B-A"))
    operators = [key for key in report[-1] if OP_FIELD.fullmatch(key)]
    costs = {k: v for k, v in SAVINGS.items() if not k.startswith(("r3_", "r5_", "ttft_"))}
    for i, row in enumerate(rows):
        a, b, diff = report[3 * i:3 * i + 3]
        row["a_request"], row["b_request"] = a["request"], b["request"]
        for key in (*FIELDS, *operators):
            row[f"a_{key}"], row[f"b_{key}"] = a.get(key), b.get(key)
            row[f"delta_{key}"] = diff[key]
        row.update({key: diff[key] for key in costs})
    print("每个 R5 的 A、B 和 B-A，末尾 AVG 为配对均值。复用率差值单位为百分点，缺失值显示为 -。")
    print("TTFT 为客户端实测值，服务端阶段存在包含关系，不能直接相加。耗时单位为 ms。")
    print("\n复用率、首 token 延迟和计算耗时")
    compute = ("ttft_ms", "fa_core_ms", "fa_proj_ms", "fa_compute_ms", "gdn_core_ms", "kvb_ms", "prefix_io_ms")
    print_table(report, {"reuse_pct": "reuse%", **{k: TIMES[k] for k in compute}}, "case")
    print("\n加载、修正、打包和写入耗时")
    print_table(report, {k: v for k, v in TIMES.items() if k not in compute}, "case")
    print("\nToken 数和复用率")
    print_table(report, TOKENS, "case")
    print("\n节省量 saved 为 A 减 B，新增开销 extra 为 B 减 A。")
    savings_fields = {**costs, "ttft_saved_ms": "TTFT_saved", "ttft_saved_pct": "saved%"}
    print_table([dict(r, row="BvsA") for r in report[2::3]], savings_fields, "case")
    for family in ("fa", "gdn", "kvb"):
        prefix = f"op_{family}_"
        for suffix, title in (("_ms", "耗时 (ms)"), ("_calls", "调用次数")):
            fields = {k: k[len(prefix):-len(suffix)] for k in operators if k.startswith(prefix) and k.endswith(suffix)}
            if fields:
                print(f"\n{family.upper()} 算子{title}")
                print_table(report, fields, "case")


def report_r5(first, second, unit, output, logs=None, skip=0, block_size=1536):
    inputs = [first, second, *(logs or ())]
    if output.resolve() in {p.resolve() for p in inputs}:
        raise ValueError("CSV 不能覆盖输入文件")
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing:
        raise ValueError("找不到输入文件 " + "、".join(missing))
    if logs:
        print(f"R5 对比 A={logs[0]} + {first}，B={logs[1]} + {second}")
    rows = compare_r5(first, second, unit, logs, skip, block_size)
    if not logs:
        print("逐条 R5 客户端耗时 (ms)，saved 为 A 减 B。")
        print_table(
            [dict(r, group=r["id"] or r["group"], row="BvsA") for r in rows],
            {"a_ttft_ms": "A_TTFT", "b_ttft_ms": "B_TTFT", "ttft_saved_ms": "TTFT_saved",
             "ttft_saved_pct": "saved%", "a_total_time_ms": "A_total", "b_total_time_ms": "B_total"},
            "case",
        )
    valid = [r for r in rows if r["text_equal"] is not None]
    same = sum(r["text_equal"] for r in valid)
    print(f"A={first}  B={second}  R5 配对 {len(rows)} 组，节省量为 A 减 B。")
    if valid:
        print(f"回答完全一致 {same}/{len(valid)} ({same / len(valid):.2%})，空回答或缺失 {len(rows) - len(valid)} 组。")
        if same < len(valid):
            print("回答不同的组号", ", ".join(str(r["group"]) for r in valid if not r["text_equal"]))
    else:
        warn("没有可比较的非空回答。")
    for field in ("ttft", "total_time"):
        pairs = [r for r in rows if r[f"{field}_saved_ms"] is not None]
        if not pairs:
            warn(f"{field} 无有效配对。")
            continue
        a = statistics.mean(r[f"a_{field}_ms"] for r in pairs)
        b = statistics.mean(r[f"b_{field}_ms"] for r in pairs)
        pct = f" ({(a - b) / a:.2%})" if a else ""
        print(f"{field} ({len(pairs)}/{len(rows)}) 平均 A={a:.2f} ms  B={b:.2f} ms  节省 {a-b:.2f} ms{pct}")
    with output.open("w", newline="", encoding="utf-8-sig") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已保存 {output}")


def main():
    parser = argparse.ArgumentParser(description="默认用脚本顶部的两份日志和两份 JSONL 对比两轮 R5。")
    parser.add_argument("log", nargs="?", type=Path, help="指定单份日志时比较同一轮 R3 和 R5")
    parser.add_argument("--compare-r5", nargs=2, type=Path, metavar=("A", "B"),
                        help="仅比较两次客户端结果的 R5 回答、TTFT 和总耗时，默认输出 kvb_r5_compare.csv")
    parser.add_argument("--predictions", type=Path, help="客户端逐请求 JSONL、JSON 或 CSV，支持 ttft_ms 和 ttft")
    parser.add_argument("--ttft-unit", choices=("s", "ms"), default="s", help="ttft 字段的单位，默认秒。ttft_ms 始终为毫秒")
    parser.add_argument("--csv", type=Path, help="输出表格，日志模式默认 ./kvb_report.csv")
    parser.add_argument("--skip", type=int, default=0, help="分组前跳过的请求数，例如预热请求")
    parser.add_argument("--block-size", type=int, default=1536, help="旧日志还原普通前缀所用物理块大小")
    args = parser.parse_args()
    if args.skip < 0 or args.block_size <= 0:
        parser.error("--skip 必须非负，--block-size 必须为正")
    if args.compare_r5 and (args.log or args.predictions or args.skip):
        parser.error("--compare-r5 直接读取两份客户端结果，不能同时指定日志、--predictions 或 --skip")
    if not args.log and not args.predictions:
        clients = args.compare_r5 or (JSONL_A, JSONL_B)
        logs = None if args.compare_r5 else (LOG_A, LOG_B)
        try:
            report_r5(*clients, args.ttft_unit, args.csv or R5_CSV, logs, args.skip, args.block_size)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    args.log = args.log or DEFAULT_LOG
    args.csv = args.csv or DEFAULT_CSV
    if args.csv and args.csv.resolve() in {p.resolve() for p in (args.log, args.predictions) if p}:
        parser.error("CSV 不能覆盖输入文件")
    try:
        with args.log.open(encoding="utf-8-sig", errors="replace") as source:
            requests = read_requests(source, args.block_size)[args.skip:]
        if args.predictions:
            attach_ttft(requests, args.predictions, args.ttft_unit)
        rows = compare(requests)
        print(f"有效分组 {len(rows) // 3 - 1}，AVG 为逐请求均值。R5-R3 的复用率差值单位为百分点。")
        print_table(rows, TOKENS)
        print("\n各阶段耗时 (ms)，缺失值显示为 -。")
        print_table(rows, TIMES)
        print("\nR5 相对 R3 (ms)，saved 正值表示节省，extra 正值表示新增。saved% 为逐组 TTFT 节省率。")
        print("cache_extra = KVB_extra + prefix_extra，stage_net = compute_saved - cache_extra，TTFT_saved = R3_TTFT - R5_TTFT")
        print_table([dict(row, row="R5vs3") for row in rows if row["row"] == "R5-R3"], SAVINGS)
        operators = [key for key in rows[-1] if OP_FIELD.fullmatch(key)]
        for family in ("fa", "gdn", "kvb"):
            prefix = f"op_{family}_"
            fields = {k: k[len(prefix):-3] for k in operators if k.startswith(prefix) and k.endswith("_ms")}
            if fields:
                print(f"\n{family.upper()} 算子累计执行时间 (ms)，已包含在阶段耗时内。")
                print_table(rows, fields)
        if operators:
            print("\n每请求平均算子耗时 (ms) 和平均调用次数，节省量为 R3 减 R5。")
            print(f"{'operator':<20} {'R3_ms':>10} {'R5_ms':>10} {'saved_ms':>10} {'R3_calls':>10} {'R5_calls':>10}")
            a, b, diff = rows[-3:]
            for key in operators:
                if key.endswith("_ms"):
                    calls = key[:-3] + "_calls"
                    values = (a[key], b[key], subtract(0, diff[key]), a.get(calls), b.get(calls))
                    print(f"{key[3:-3]:<20}", " ".join(f"{v:10.3f}" if v is not None else f"{'-':>10}" for v in values))
        else:
            warn("没有算子明细，如需记录请在服务端设置 kvb_operator_timing: true。")
        with args.csv.open("w", newline="", encoding="utf-8-sig") as dest:
            writer = csv.DictWriter(dest, ["group", "row", "request", *FIELDS, *SAVINGS, *operators], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"已保存 {args.csv}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
