#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

"""Build trace_model.xlsx / trace_model_avg.xlsx from the reports of parse_logs.py.

Usage::

    python process_trace_model.py [input_dir] [output_dir]

Without arguments both directories are the directory of this script, which is the behaviour of the
original script. Exit codes: 0 = report written (single sheets may be skipped with a [WARN] message);
1 = no sheet could be written (missing workbook, sheet or dependency); 2 = invalid command line.
"""

import argparse
import os
import sys

WORKBOOK_NAMES = ("engine_step.xlsx", "time_analysis.xlsx", "trace_model.xlsx", "trace_model_avg.xlsx")

sheet_configs = [
    {"source_sheet": "engine_step", "target_sheet": "engine_step"},
    {"source_sheet": "decode_engine_step", "target_sheet": "decode_engine_step"},
]

# output column -> (end column, start column) of the time_analysis sheet; value = (end - start) * 1000
time_columns = [
    ("tokenizer排队耗时(ms)", "Get prefill engine request and start pickle", "PD api server get request"),
    ("tokenizer耗时(ms)", "Finish process request in prefill engine", "Get prefill engine request and start pickle"),
    ("waiting队列耗时(ms)", "Prefill add waiting queue", "Start process request in prefill engine"),
    ("schedule耗时(ms)", "success add to seq groups", "try to schedule in waiting queue"),
    ("pull kv耗时(ms)", "Finish pull kv", "Start pull kv"),
    ("pull kv排队耗时(ms)", "Start pull kv", "Add need pulling sequence"),
]


def _workbook_paths(input_dir, output_dir):
    """(engine_step, time_analysis, trace_model, trace_model_avg): the inputs lie in input_dir."""
    src_engine, src_time = (os.path.join(input_dir, name) for name in WORKBOOK_NAMES[:2])
    dst, dst_avg = (os.path.join(output_dir, name) for name in WORKBOOK_NAMES[2:])
    return src_engine, src_time, dst, dst_avg


def default_paths():
    """The four workbooks in the directory of this script (the behaviour without arguments)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return _workbook_paths(script_dir, script_dir)


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Build trace_model.xlsx and trace_model_avg.xlsx from the parse_logs.py reports.",
        epilog="Exit codes: 0 report written; 1 no sheet could be written; 2 invalid command line.",
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        help="directory holding engine_step.xlsx and time_analysis.xlsx (default: the directory of this script)",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        help="directory for trace_model.xlsx and trace_model_avg.xlsx (default: the input directory)",
    )
    args = parser.parse_args(argv)
    input_dir = args.input_dir or os.path.dirname(os.path.abspath(__file__))
    return input_dir, args.output_dir or input_dir


def _read_sheet(pd, path, sheet_name):
    """The sheet as a DataFrame, or None (with a message) when the workbook or the sheet is unusable."""
    if not os.path.isfile(path):
        return None  # already reported by main()
    try:
        return pd.read_excel(path, sheet_name=sheet_name)
    except (ValueError, KeyError, IndexError) as exc:
        print(f"[WARN] sheet {sheet_name!r} of {path} cannot be read ({exc}); skipped.")
        return None


def _numeric_column(pd, df, column, missing):
    """Column as numbers ("-" or garbage becomes NaN); a missing column is reported and returned as NaN."""
    if column not in df.columns:
        missing.add(column)
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df[column], errors="coerce")


def _text_column(pd, df, column, missing, fill=""):
    if column not in df.columns:
        missing.add(column)
        return pd.Series(fill, index=df.index, dtype=object)
    return df[column]


def _report_missing(sheet, missing):
    if missing:
        columns = ", ".join(sorted(missing))
        print(f"[{sheet}] WARN: column(s) not found: {columns}; dependent output columns are left empty.")


def _append_average(result, avg_row, label_columns):
    """Append the row that holds the column averages."""
    averages = {column: avg_row[column] for column in avg_row if column != "来源"}
    result.loc[len(result)] = {**label_columns, **averages}


def _engine_step_model(pd, df, target_sheet):
    missing = set()
    result = pd.DataFrame()
    result["node"] = _text_column(pd, df, "node", missing)
    result["total_tokens"] = _numeric_column(pd, df, "total_tokens", missing)
    result["engine step总耗时(ms)"] = _numeric_column(pd, df, "execute time(ms)", missing)
    result["模型执行耗时(ms)"] = _numeric_column(pd, df, "execute_model_cost_time(ms)", missing)
    result["前处理耗时(ms)"] = (
        _numeric_column(pd, df, "execute_model_start_time", missing)
        - _numeric_column(pd, df, "engine_step start", missing)
    ) * 1000
    result["后处理耗时(ms)"] = (
        _numeric_column(pd, df, "engine_step end", missing) - _numeric_column(pd, df, "execute_model_end_time", missing)
    ) * 1000
    _report_missing(target_sheet, missing)

    avg_row = {"来源": target_sheet}
    for column in result.columns:
        if column != "node":
            avg_row[column] = result[column].mean()

    _append_average(result, avg_row, {"node": "平均值"})
    return result, avg_row


def _time_analysis_model(pd, df_ta):
    if "RequestID" not in df_ta.columns:
        print("[time_analysis] WARN: column(s) not found: RequestID; sheet skipped.")
        return None
    # The first row only holds the Chinese column labels. Drop it and close the gap in the index:
    # the averages are appended with loc[len(result)], which must not hit the label of a kept row.
    request_ids = df_ta["RequestID"]
    df_ta = df_ta[request_ids.notna() & (request_ids.astype(str).str.strip() != "")].reset_index(drop=True)
    if df_ta.empty:
        print("[time_analysis] WARN: no data rows; only the averages are written.")

    missing = set()
    result_ta = pd.DataFrame()
    result_ta["request p_node"] = _text_column(pd, df_ta, "P_NODE", missing, fill="-")
    result_ta["request d_node"] = _text_column(pd, df_ta, "D_NODE", missing, fill="-")
    for output_column, end_column, start_column in time_columns:
        result_ta[output_column] = (
            _numeric_column(pd, df_ta, end_column, missing) - _numeric_column(pd, df_ta, start_column, missing)
        ) * 1000
    _report_missing("time_analysis", missing)

    avg_row_ta = {"来源": "time_analysis"}
    for column in result_ta.columns:
        if column not in ("request p_node", "request d_node"):
            avg_row_ta[column] = result_ta[column].mean()

    _append_average(result_ta, avg_row_ta, {"request p_node": "平均值", "request d_node": ""})
    return result_ta, avg_row_ta


def main(argv=None):
    input_dir, output_dir = _parse_args(argv)
    src_engine, src_time, dst, dst_avg = _workbook_paths(input_dir, output_dir)
    missing = [path for path in (src_engine, src_time) if not os.path.isfile(path)]
    for path in missing:
        print(f"[WARN] workbook not found: {path}")
    if len(missing) == 2:
        return 1
    try:
        import openpyxl  # noqa: F401
        import pandas as pd
    except ImportError as exc:
        print(f"[ERROR] reading the workbooks needs pandas and openpyxl ({exc}).")
        return 1

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.max_colwidth", None)

    results = []
    for config in sheet_configs:
        df = _read_sheet(pd, src_engine, config["source_sheet"])
        if df is not None:
            modelled = _engine_step_model(pd, df, config["target_sheet"])
            if modelled is not None:
                results.append((config["target_sheet"], *modelled))
    df_ta = _read_sheet(pd, src_time, "time_analysis")
    if df_ta is not None:
        modelled = _time_analysis_model(pd, df_ta)
        if modelled is not None:
            results.append(("time_analysis", *modelled))
    if not results:
        print("[ERROR] no sheet could be modelled; nothing was written.")
        return 1

    os.makedirs(output_dir, exist_ok=True)
    avg_rows = []
    with pd.ExcelWriter(dst, engine="openpyxl") as writer:
        for target_sheet, result, avg_row in results:
            result.to_excel(writer, sheet_name=target_sheet, index=False)
            print(f"[{target_sheet}] Done! Rows: {len(result)}")
            print(result.to_string())
            avg_rows.append(avg_row)

    print(f"\nAll sheets saved to {dst}")

    avg_df = pd.DataFrame(avg_rows)
    avg_df.set_index("来源", inplace=True)
    avg_df.reset_index(inplace=True)
    avg_df.to_excel(dst_avg, index=False)
    print(f"\nAverages saved to {dst_avg}")
    print(avg_df.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
