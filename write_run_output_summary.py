#!/usr/bin/env python3
"""
run_ae.sh 结束时写入本次运行产出清单 JSON（供上游 Java 等服务读取）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from datetime import datetime, timedelta
from typing import Any, List


def _norm_account(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p.rstrip("/") + "/"))


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SAFE_TIME_ISO_RE = re.compile(r"^\d{8}T\d{6}Z$")
_SAFE_TIME_NUM_RE = re.compile(r"^\d{14}$")
STATE_OK = 0  # [Sonar][重复字面量] 统一 state 常量
STATE_FAILED = 1
STATE_INCOMPLETE = -2


def _safe_join(base_dir: str, *parts: str) -> str:
    base_abs = os.path.abspath(base_dir)
    target_abs = os.path.abspath(os.path.join(base_abs, *parts))
    if os.path.commonpath([base_abs, target_abs]) != base_abs:
        raise ValueError(f"path traversal blocked: {target_abs}")
    return target_abs


def _validate_id(name: str, value: str) -> str:
    if not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"invalid {name}: {value}")
    return value


def _validate_time_inputs(forecast_time: str, result_time_iso: str) -> None:
    if not _SAFE_TIME_NUM_RE.fullmatch(forecast_time):
        raise ValueError(f"invalid forecast_time: {forecast_time}")
    if not _SAFE_TIME_ISO_RE.fullmatch(result_time_iso):
        raise ValueError(f"invalid result_time_iso: {result_time_iso}")


def _to_path(p: str, account: str, relative: bool) -> str:
    ap = os.path.abspath(p)
    if not relative:
        return ap
    base = _norm_account(account)
    try:
        return os.path.relpath(ap, base)
    except ValueError:
        return ap


def _expected_tiff_paths(forecast_time: str, n_steps: int, tiff_root: str) -> List[str]:
    """与 step5 一致：tiff/YYYYMMDD/CREF_PRE_<该步时刻>.tif"""
    t0 = datetime.strptime(forecast_time, "%Y%m%d%H%M%S")
    out = []
    for i in range(n_steps):
        ts = t0 + timedelta(minutes=6 * i)
        name = f"CREF_PRE_{ts.strftime('%Y%m%d%H%M%S')}.tif"
        day = ts.strftime("%Y%m%d")
        out.append(os.path.join(tiff_root, day, name))
    return out


def _collect_missing_cref_warnings(stations, cref_dir, forecast_time):
    """[Sonar][复杂度] 抽离缺失 CREF JSON 检查逻辑。"""
    warnings = []
    for sta in stations:
        safe_sta = _validate_id("station", sta)
        p = _safe_join(cref_dir, f"CREF_PRE_{forecast_time}_{safe_sta}.json")
        if not os.path.isfile(p):
            warnings.append(f"missing_cref_station_json:{safe_sta}")
    return warnings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", required=True)
    ap.add_argument("--start-date", required=True, help="起报时间 YYYYmmddHHMMSS，与输出 JSON 文件名一致")
    ap.add_argument("--forecast-time", required=True, help="Step5/6 用的 forecast_time（result_time_file）")
    ap.add_argument("--result-date-str", required=True, help="预报日 YYYYmmdd")
    ap.add_argument("--result-time-iso", required=True, help="如 20260414T024800Z，用于链路 GeoJSON  glob")
    ap.add_argument("--stations", nargs="*", default=[], help="站点 id 列表")
    ap.add_argument("--exit-code", type=int, default=0)
    ap.add_argument("--run-phase", default="unknown", help="脚本退出前最后进入的阶段标记")
    ap.add_argument("--relative-to-account", action="store_true", help="路径写为相对 account 根目录")
    ap.add_argument("--cref-output-root", required=True)
    ap.add_argument("--json-output-dir", required=True)
    ap.add_argument("--tiff-output-dir", required=True)
    ap.add_argument("--run-step1", type=int, default=1)
    ap.add_argument("--run-step2", type=int, default=1)
    ap.add_argument("--run-step34", type=int, default=1)
    ap.add_argument("--run-step5", type=int, default=1)
    ap.add_argument("--run-step6", type=int, default=1)
    ap.add_argument("--tif-steps", type=int, default=20, help="与 step5 预报步数一致（默认 20）")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    _validate_time_inputs(args.forecast_time, args.result_time_iso)

    account = _norm_account(args.account)
    cref_dir = _safe_join(args.cref_output_root, args.result_date_str)
    json_out_dir = os.path.abspath(args.json_output_dir)
    out_json = os.path.abspath(args.out_json)

    cref_json_output: List[str] = []
    for sta in args.stations:
        safe_sta = _validate_id("station", sta)
        p = _safe_join(cref_dir, f"CREF_PRE_{args.forecast_time}_{safe_sta}.json")
        if os.path.isfile(p):
            cref_json_output.append(_to_path(p, account, args.relative_to_account))

    pat = os.path.join(json_out_dir, f"LA_*_{args.result_time_iso}_*.geojson")
    link_paths = sorted(glob.glob(pat))
    link_geojson_output = [_to_path(p, account, args.relative_to_account) for p in link_paths]

    pre_tiff_output: List[str] = []
    for p in _expected_tiff_paths(args.forecast_time, args.tif_steps, args.tiff_output_dir):
        if os.path.isfile(p):
            pre_tiff_output.append(_to_path(p, account, args.relative_to_account))

    # state：0 全程成功；1 进程非 0 退出；-2 进程 0 但关键产出不完整（尽力检测）
    exit_code = int(args.exit_code)
    warnings: List[str] = []
    if exit_code == 0:
        if args.run_step6 and args.stations:
            warnings.extend(_collect_missing_cref_warnings(args.stations, cref_dir, args.forecast_time))
        if args.run_step34 and not link_geojson_output:
            warnings.append("no_link_geojson_matched")
        if args.run_step5 and len(pre_tiff_output) < args.tif_steps:
            warnings.append(f"tiff_count_low:{len(pre_tiff_output)}/{args.tif_steps}")
    # [Sonar][复杂度] 拆分嵌套条件表达式，避免 nested conditional
    if exit_code != 0:
        state: Any = STATE_FAILED
    elif warnings:
        state = STATE_INCOMPLETE
    else:
        state = STATE_OK
    payload: dict[str, Any] = {
        "state": state,
        "exit_code": exit_code,
        "run_phase": args.run_phase,
        "start_date": args.start_date,
        "forecast_time": args.forecast_time,
        "result_date_str": args.result_date_str,
        "result_time_iso": args.result_time_iso,
        "cref_json_output": sorted(cref_json_output),
        "link_geojson_output": link_geojson_output,
        "pre_tiff_output": pre_tiff_output,
    }
    if warnings:
        payload["warnings"] = warnings

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[run_summary] 已写入: {out_json}  state={state}  exit_code={exit_code}")


if __name__ == "__main__":
    main()
