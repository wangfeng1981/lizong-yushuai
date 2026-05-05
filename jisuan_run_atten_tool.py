#!/usr/bin/env python3
"""
链路雨衰计算工具入口。
输入：程引文件（时间,方位角,仰角）或地面站 JSON（站点经纬高 + 卫星经纬度与时间范围）；
输出：CREF 与当前频段雨衰 JSON（x/y1/y2）。有程引时主结果命名 atten_result_*；无程引时主结果命名为
{开始时间}_{站点id}_{卫星经度}_{频段}.json；程引填回结果写入 json_output。
模型仅 38 GHz，非 Q 频段时按 ITU-R P.838-3 换算。
"""
import os
import sys
import json
import argparse
import subprocess
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# 确保能导入同目录及上级目录模块
JISUAN_DIR = os.path.dirname(os.path.abspath(__file__))
SCR_DIR = os.path.dirname(JISUAN_DIR)
if SCR_DIR not in sys.path:
    sys.path.insert(0, SCR_DIR)

# 频段名 -> 频率(GHz)，模型仅 38 GHz，其它频段按 ITU-R P.838-3 换算
BAND_FREQ_GHZ = {
    "C": 6.0,
    "Ka": 30.0,
    "Ku": 14.0,
    "Q": 38.0,
    "V": 50.0,
}
MODEL_FREQ_GHZ = 38.0
RUN_PHASE_RUNNING = "running"  # [Sonar][重复字面量] 统一阶段字面量
RUN_PHASE_DONE = "done"
MODE_REF = "ref_file"
MODE_NO_REF = "no_ref"


def _itu_coeff(freq, a, b, c, m, ck):
    log_f = np.log10(freq)
    return 10 ** (np.sum(a * np.exp(-((log_f - b) / c) ** 2)) + m * log_f + ck)


def _itu_alpha(freq, a, b, c, m, ca):
    log_f = np.log10(freq)
    return np.sum(a * np.exp(-((log_f - b) / c) ** 2)) + m * log_f + ca


def _itu838_k_alpha(freq_ghz, elevation_deg, pol_tilt_deg=45.0):
    elevation_deg = np.asarray(elevation_deg, dtype=np.float64)
    _KH_A = np.array([-5.33980, -0.35351, -0.23789, -0.94158])
    _KH_B = np.array([-0.10008, 1.26970, 0.86036, 0.64552])
    _KH_C = np.array([1.13098, 0.45400, 0.15354, 0.16817])
    _KH_MK, _KH_CK = -0.18961, 0.71147
    _KV_A = np.array([-3.80595, -3.44965, -0.39902, 0.50167])
    _KV_B = np.array([0.56934, -0.22911, 0.73042, 1.07319])
    _KV_C = np.array([0.81061, 0.51059, 0.11899, 0.27195])
    _KV_MK, _KV_CK = -0.16398, 0.63297
    _AH_A = np.array([-0.14318, 0.29591, 0.32177, -5.37610, 16.1721])
    _AH_B = np.array([1.82442, 0.77564, 0.63773, -0.96230, -3.29980])
    _AH_C = np.array([-0.55187, 0.19822, 0.13164, 1.47828, 3.43990])
    _AH_MA, _AH_CA = 0.67849, -1.95537
    _AV_A = np.array([-0.07771, 0.56727, -0.20238, -48.2991, 48.5833])
    _AV_B = np.array([2.33840, 0.95545, 1.14520, 0.791669, 0.791459])
    _AV_C = np.array([-0.76284, 0.54039, 0.26809, 0.116226, 0.116479])
    _AV_MA, _AV_CA = -0.053739, 0.83433
    k_h = _itu_coeff(freq_ghz, _KH_A, _KH_B, _KH_C, _KH_MK, _KH_CK)
    k_v = _itu_coeff(freq_ghz, _KV_A, _KV_B, _KV_C, _KV_MK, _KV_CK)
    a_h = _itu_alpha(freq_ghz, _AH_A, _AH_B, _AH_C, _AH_MA, _AH_CA)
    a_v = _itu_alpha(freq_ghz, _AV_A, _AV_B, _AV_C, _AV_MA, _AV_CA)
    cos2 = np.cos(np.radians(elevation_deg)) ** 2 * np.cos(np.radians(2.0 * pol_tilt_deg))
    k = (k_h + k_v + (k_h - k_v) * cos2) / 2.0
    alpha = (k_h * a_h + k_v * a_v + (k_h * a_h - k_v * a_v) * cos2) / (2.0 * k)
    return k, alpha


def scale_rain_attenuation_local(A_src, src_freq_ghz, dst_freq_ghz, elevation_deg, pol_tilt_deg=45.0):
    """从源频段雨衰换算到目标频段 (ITU-R P.838-3)。"""
    A_src = np.asarray(A_src, dtype=np.float64)
    elevation_deg = np.asarray(elevation_deg, dtype=np.float64)
    if elevation_deg.shape != A_src.shape:
        raise ValueError("elevation_deg must have same shape as A_src")
    k_src, alpha_src = _itu838_k_alpha(src_freq_ghz, elevation_deg, pol_tilt_deg)
    k_dst, alpha_dst = _itu838_k_alpha(dst_freq_ghz, elevation_deg, pol_tilt_deg)
    R_eff = np.power(np.maximum(A_src, 0.0) / k_src, 1.0 / alpha_src)
    return k_dst * np.power(R_eff, alpha_dst)


OUTPUT_DIR_DEFAULT = os.path.join(JISUAN_DIR, "output")
JSON_OUTPUT_DIR_DEFAULT = os.path.join(JISUAN_DIR, "json_output")
OUTPUT_PARAMS_DIR_DEFAULT = os.path.join(JISUAN_DIR, "output_params")
# 约定与 scr 一致：step1 输出 data/YYYYMMDD，step2 输出 results/YYYYMMDD
RESULTS_DIR_DEFAULT = os.path.normpath(os.path.join(SCR_DIR, "..", "results"))

# 程引文件格式：首行 #时间,方位角,仰角 或 #时间  方位角  仰角，后续行 时间,方位角,仰角
REF_TIME_FMTS = ["%Y-%m-%d %H:%M:%S", "%Y%m%d %H%M%S", "%Y%m%d%H%M%S"]


def _parse_time_like(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    s = s.replace("Z", "").split("+")[0].strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y%m%d%H%M%S", "%Y%m%d %H%M%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        compact = s.replace("-", "").replace(":", "").replace("T", "").replace(" ", "")[:14]
        return datetime.strptime(compact, "%Y%m%d%H%M%S")
    except Exception:
        return None


def write_run_report(report_path, payload):
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _build_run_report_payload(
    state,
    exit_code,
    run_phase,
    start_date,
    forecast_time,
    result_date_str,
    result_time_iso,
    station_json_path,
    atten_json_output,
    filled_json_output,
    error_message="",
    mode=None,
):
    """[Sonar][复杂度/重复字面量] 统一报告结构，减少 main 中重复 dict。"""
    payload = {
        "state": state,
        "exit_code": exit_code,
        "run_phase": run_phase,
        "start_date": start_date,
        "forecast_time": forecast_time,
        "result_date_str": result_date_str,
        "result_time_iso": result_time_iso,
        "input_json": station_json_path,
        "atten_json_output": atten_json_output,
        "filled_json_output": filled_json_output,
        "error_message": error_message,
    }
    if mode is not None:
        payload["mode"] = mode
    return payload


def _resolve_time_mode(ref_path, station_json_path):
    """[Sonar][复杂度] 抽离有/无程引的时间准备逻辑。"""
    use_ref = False
    if ref_path and os.path.isfile(ref_path):
        try:
            # 1A) 有程引：程引时间为“预报目标时刻”，雷达用“程引起始 - 1 小时”起报
            ref_start_dt, azel_list = parse_ref_file(ref_path)
            use_ref = True
            print("[1] 解析程引: 预报目标起始 =", ref_start_dt.strftime("%Y-%m-%d %H:%M:%S"), ", 前20点 (az,el) 数 =", len(azel_list))
            sat_lon = sat_lat = sat_alt = None
            date_str = ref_start_dt.strftime("%Y%m%d")
            radar_start_dt = ref_start_dt - timedelta(hours=1)
            start_str = radar_start_dt.strftime("%Y%m%d%H%M%S")
            end_dt = radar_start_dt + timedelta(minutes=9 * 6)
            end_str = end_dt.strftime("%Y%m%d%H%M%S")
            start_str_pre = ref_start_dt.strftime("%Y%m%d%H%M%S")
            print("  雷达起报时间:", radar_start_dt.strftime("%Y-%m-%d %H:%M:%S"), "-> 预报起始:", start_str_pre, ", 日期:", date_str)
            return {
                "use_ref": use_ref,
                "ref_start_dt": ref_start_dt,
                "ref_end_dt": None,
                "sat_lon": sat_lon,
                "sat_lat": sat_lat,
                "sat_alt": sat_alt,
                "azel_list": azel_list,
                "date_str": date_str,
                "start_str": start_str,
                "end_str": end_str,
                "start_str_pre": start_str_pre,
            }
        except ValueError as e:
            print(f"[1] 提示: 程引文件解析失败，自动切换无程引模式。原因: {e}")

    # 1B) 无程引：由参数 JSON 提供卫星经纬度 + 时间范围
    ref_start_dt, ref_end_dt, sat_lon, sat_lat, sat_alt = parse_sat_time_from_json(station_json_path)
    azel_list = [(0.0, 25.0)] * 20
    print("[1] 无程引模式: 使用 JSON 时间范围与卫星经纬高")
    print("  时间范围:", ref_start_dt.strftime("%Y-%m-%d %H:%M:%S"), "->", ref_end_dt.strftime("%Y-%m-%d %H:%M:%S"))
    print("  卫星经纬高:", sat_lon, sat_lat, sat_alt)
    date_str = ref_start_dt.strftime("%Y%m%d")
    radar_start_dt = ref_start_dt - timedelta(hours=1)
    radar_end_dt = ref_end_dt - timedelta(hours=1)
    start_str = radar_start_dt.strftime("%Y%m%d%H%M%S")
    end_str = radar_end_dt.strftime("%Y%m%d%H%M%S")
    start_str_pre = ref_start_dt.strftime("%Y%m%d%H%M%S")
    print("  雷达起止时间:", radar_start_dt.strftime("%Y-%m-%d %H:%M:%S"), "->", radar_end_dt.strftime("%Y-%m-%d %H:%M:%S"), ", 日期:", date_str)
    return {
        "use_ref": False,
        "ref_start_dt": ref_start_dt,
        "ref_end_dt": ref_end_dt,
        "sat_lon": sat_lon,
        "sat_lat": sat_lat,
        "sat_alt": sat_alt,
        "azel_list": azel_list,
        "date_str": date_str,
        "start_str": start_str,
        "end_str": end_str,
        "start_str_pre": start_str_pre,
    }


def _parse_ref_line(line):
    """解析一行程引，返回 (datetime, az, el) 或 None。"""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        parts = [p.strip() for p in line.split()]
    if len(parts) < 3:
        return None
    t_str, az_str, el_str = parts[0], parts[1], parts[2]
    dt = None
    for fmt in REF_TIME_FMTS:
        try:
            dt = datetime.strptime(t_str.strip(), fmt)
            break
        except Exception:
            continue
    if dt is None:
        try:
            compact = t_str.replace("-", "").replace(":", "").replace(" ", "")[:14]
            dt = datetime.strptime(compact, "%Y%m%d%H%M%S")
        except Exception:
            return None
    return dt, float(az_str), float(el_str)


def parse_ref_file_full(ref_path):
    """解析程引文件全部行，返回 [(datetime, az, el), ...]。"""
    rows = []
    with open(ref_path, "r", encoding="utf-8") as f:
        for line in f:
            parsed = _parse_ref_line(line)
            if parsed:
                rows.append(parsed)
    return rows


def parse_ref_file(ref_path):
    """
    解析程引文件，返回 (start_dt, list of (az, el))。
    时间按第一行；方位角、仰角取前 20 个点（不足则重复最后一个，超过则截断）。
    """
    rows = parse_ref_file_full(ref_path)
    if not rows:
        raise ValueError(f"程引文件无有效数据: {ref_path}")
    start_dt = rows[0][0]
    # 取 20 个 (az, el)，不足重复最后一个
    n_need = 20
    azel_list = [(r[1], r[2]) for r in rows[:n_need]]
    while len(azel_list) < n_need:
        azel_list.append(azel_list[-1] if azel_list else (0.0, 0.0))
    return start_dt, azel_list


def parse_station_json(json_path):
    """
    解析地面站 JSON，支持两种风格：
    - 新格式：station_name（中文名）、id（站点代码，用于文件名）、lon/lat/alt、bands
    - 旧格式：stationName、lat/lon/alt、band/bands
    站名用于流程与文件名：优先 id，否则 station_name / stationName / name。
    返回 (sta_name, lat, lon, alt, band)。经纬高必填。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # 流程用站名（文件名、step 参数）：优先 id，否则 station_name / stationName / name
    sta_name = data.get("id")
    if not sta_name:
        sta_name = data.get("station_name") or data.get("stationName") or data.get("name")
    if not sta_name:
        raise ValueError("地面站 JSON 需包含 id、station_name、stationName 或 name 之一")
    sta_name = str(sta_name).strip()
    lat = data.get("lat") if "lat" in data else data.get("latitude")
    lon = data.get("lon") if "lon" in data else data.get("longitude")
    alt = data.get("alt") if "alt" in data else data.get("h")
    if alt is None and "elevation" in data:
        alt = data.get("elevation")
    if lat is None or lon is None or alt is None:
        raise ValueError(
            "地面站 JSON 需包含经纬高：lat、lon、alt（或 latitude/longitude、h/elevation）"
        )
    lat, lon, alt = float(lat), float(lon), float(alt)
    raw_bands = data.get("band") or data.get("bands")
    if isinstance(raw_bands, str):
        raw_bands = [raw_bands]
    if not raw_bands:
        band = "Q"
    else:
        _norm = {"C": "C", "KA": "Ka", "KU": "Ku", "Q": "Q", "V": "V"}
        key = _norm.get(str(raw_bands[0]).strip().upper())
        band = key if key else "Q"
    return sta_name, lat, lon, alt, band


def parse_sat_time_from_json(json_path):
    """
    从参数 JSON 读取无程引模式所需信息：
    - 时间范围: start_time/start_str/begin_time/time_range.start 等
    - 卫星经纬高: sat_lon/satellite_lon, sat_lat/satellite_lat, sat_alt(可缺省，默认 GEO 高度)
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    def pick(*keys):
        for k in keys:
            if isinstance(k, tuple):
                obj = data
                ok = True
                for part in k:
                    if isinstance(obj, dict) and part in obj:
                        obj = obj[part]
                    else:
                        ok = False
                        break
                if ok:
                    return obj
            else:
                if k in data:
                    return data[k]
        return None

    start_v = pick(
        "start_time", "startTime", "start_str", "start",
        ("time_range", "start"), ("timeRange", "start"),
        ("time_window", "start"), ("window", "start")
    )
    end_v = pick(
        "end_time", "endTime", "end_str", "end",
        ("time_range", "end"), ("timeRange", "end"),
        ("time_window", "end"), ("window", "end")
    )
    sat_lon = pick("sat_lon", "satellite_lon", "satLon", ("satellite", "lon"), ("satellite", "longitude"))
    sat_lat = pick("sat_lat", "satellite_lat", "satLat", ("satellite", "lat"), ("satellite", "latitude"))
    sat_alt = pick("sat_alt", "satellite_alt", "satAlt", ("satellite", "alt"), ("satellite", "height"))

    start_dt = _parse_time_like(start_v)
    end_dt = _parse_time_like(end_v)
    if start_dt is None:
        raise ValueError(
            "无程引模式下参数 JSON 必须提供起始时间（如 start_time/start_str/time_range.start）"
        )
    if end_dt is None:
        end_dt = start_dt + timedelta(minutes=19 * 6)
    if end_dt < start_dt:
        raise ValueError("参数 JSON 的结束时间早于开始时间")

    if sat_lon is None or sat_lat is None:
        raise ValueError(
            "无程引模式下参数 JSON 必须提供卫星经纬度（sat_lon/sat_lat 或 satellite.lon/satellite.lat）"
        )

    sat_lon = float(sat_lon)
    sat_lat = float(sat_lat)
    sat_alt = float(sat_alt) if sat_alt is not None else 35786000.0
    return start_dt, end_dt, sat_lon, sat_lat, sat_alt


def run_step1(data_dir, save_dir, start_str, end_str, sta_name, center_lat, center_lon, cpu_count=4, half_size=128):
    env = os.environ.copy()
    env["PYTHONPATH"] = SCR_DIR + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        os.path.join(SCR_DIR, "step1_npz_part.py"),
        "--data_dir", data_dir,
        "--save_dir", save_dir,
        "--start_str", start_str,
        "--end_str", end_str,
        "--cpu_count", str(cpu_count),
        "--sta_name", sta_name,
        "--half_size", str(half_size),
        "--lat", str(center_lat),
        "--lon", str(center_lon),
    ]
    r = subprocess.run(cmd, cwd=SCR_DIR, env=env)
    if r.returncode != 0:
        raise RuntimeError("step1_npz_part.py 执行失败")


def run_step2(model_dir, data_dir, save_dir, start_str, end_str, sta_name, batch_size=1, step2_model="diffcast"):
    env = os.environ.copy()
    env["PYTHONPATH"] = SCR_DIR + os.pathsep + env.get("PYTHONPATH", "")
    step2_key = str(step2_model).strip().lower()
    if step2_key in ("diffcast", "new"):
        cmd = [
            sys.executable,
            os.path.join(SCR_DIR, "step2_diffcast_infer.py"),
            "--backbone", "phydnet",
            "--use_diff",
            "--ckpt_milestone", model_dir,
            "--data_path", data_dir,
            "--output_dir", save_dir,
            "--start_str", start_str,
            "--sta_name", sta_name,
            "--batch_size", str(batch_size),
        ]
        err_name = "step2_diffcast_infer.py"
    elif step2_key in ("ncn", "old"):
        cmd = [
            sys.executable,
            os.path.join(SCR_DIR, "step2_ncn_infer.py"),
            "--model_dir", model_dir,
            "--data_dir", data_dir,
            "--save_dir", save_dir,
            "--start_str", start_str,
            "--end_str", end_str,
            "--sta_name", sta_name,
            "--batch_size", str(batch_size),
        ]
        err_name = "step2_ncn_infer.py"
    else:
        raise ValueError(f"unsupported step2_model={step2_model!r}, use diffcast/new or ncn/old")
    r = subprocess.run(cmd, cwd=SCR_DIR, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"{err_name} 执行失败")


def run_step3_1(nc_root, save_dir, start_str, sta_name, ref_file=None, cpu=4, n_pos=20,
                center_lat=None, center_lon=None, center_alt=None,
                sat_lon=None, sat_lat=None, sat_alt=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = SCR_DIR + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        os.path.join(JISUAN_DIR, "step3_1_nc2csv_dz_ae.py"),
        "--nc_root", nc_root,
        "--save_dir", save_dir,
        "--start_str", start_str,
        "--cpu", str(cpu),
        "--n_pos", str(n_pos),
        "--sta_name", sta_name,
    ]
    if ref_file:
        cmd += ["--ref_file", ref_file, "--use_ae"]
    if center_lat is not None and center_lon is not None and center_alt is not None:
        cmd += ["--center_lat", str(center_lat), "--center_lon", str(center_lon), "--center_alt", str(center_alt)]
    if sat_lon is not None and sat_lat is not None:
        cmd += ["--sat_lon", str(sat_lon), "--sat_lat", str(sat_lat)]
        if sat_alt is not None:
            cmd += ["--sat_alt", str(sat_alt)]
    r = subprocess.run(cmd, cwd=SCR_DIR, env=env)
    if r.returncode != 0:
        raise RuntimeError("step3_1_nc2csv_dz_ae.py 执行失败")


def run_step3_2(model_dir, data_dir, save_dir, start_str, sta_name, batch_size=1, freq_ghz=38.0):
    env = os.environ.copy()
    env["PYTHONPATH"] = SCR_DIR + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        os.path.join(JISUAN_DIR, "step3_2_infer.py"),
        "--model_dir", model_dir,
        "--data_dir", data_dir,
        "--save_dir", save_dir,
        "--start_str", start_str,
        "--sta_name", sta_name,
        "--freq_ghz", str(freq_ghz),
        "--batch_size", str(batch_size),
    ]
    r = subprocess.run(cmd, cwd=SCR_DIR, env=env)
    if r.returncode != 0:
        raise RuntimeError("step3_2_infer.py 执行失败")


def _time_to_iso_str(t_str):
    """[Sonar][重复字面量] 统一时间字符串输出规范。"""
    if "T" in t_str:
        return t_str.replace("Z", "").split("+")[0].strip()
    return t_str.strip().replace(" ", "T")


def _build_results_from_dataframes(df_cref, atten_band, azel_list, n_row):
    """[Sonar][复杂度] 抽离结果构建循环，缩短 main。"""
    results = []
    for i in range(n_row):
        t = df_cref.iloc[i]["Time"]
        cref = float(df_cref.iloc[i]["CREF"])
        az, el = azel_list[i]
        results.append({
            "time": _time_to_iso_str(str(t)),
            "azimuth": round(az, 4),
            "elevation": round(el, 4),
            "cref": round(cref, 4),
            "atten": round(float(atten_band[i]), 4),
        })
    return results


def _fill_ref_json_if_needed(ref_path, use_ref, results, start_str_pre, sta_name, band, json_output_dir):
    """[Sonar][复杂度] 抽离程引回填逻辑；无回填时返回 None。"""
    ref_rows = parse_ref_file_full(ref_path) if use_ref else []
    if not (ref_rows and len(results) > 0):
        print("[11] 填回程引: 无程引行或无结果，跳过.")
        return ref_rows, None

    print("[11] 填回程引: 程引总行数 =", len(ref_rows), ", 插值到每行时间")

    def _parse_result_time(s):
        s = s.replace("Z", "").split("+")[0].strip()
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")

    res_times = [_parse_result_time(r["time"]) for r in results]
    res_epoch = np.array([t.timestamp() for t in res_times])
    res_cref = np.array([r["cref"] for r in results])
    res_atten = np.array([r["atten"] for r in results])
    filled_x, filled_y1, filled_y2 = [], [], []
    az0, el0 = ref_rows[0][1], ref_rows[0][2]
    for dt, az, el in ref_rows:
        t_epoch = dt.timestamp()
        filled_x.append(dt.strftime("%Y-%m-%dT%H:%M:%S"))
        filled_y1.append(round(float(np.interp(t_epoch, res_epoch, res_cref)), 4))
        filled_y2.append(round(float(np.interp(t_epoch, res_epoch, res_atten)), 4))
    json_out_name = f"{start_str_pre}_{sta_name}_{az0}_{el0}_{band}.json"
    json_out_path = os.path.join(json_output_dir, json_out_name)
    json_out = {"x": filled_x, "y1": filled_y1, "y2": filled_y2}
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=2)
    print("     程引填回已保存:", json_out_path)
    return ref_rows, json_out_path


def main():
    parser = argparse.ArgumentParser(description="链路雨衰计算工具：优先程引文件；无程引时按参数 JSON 的卫星经纬度+时间范围计算")
    parser.add_argument("--ref_file", type=str, default="", help="程引文件路径，格式：时间,方位角,仰角；若存在则优先使用")
    parser.add_argument("--station_json", type=str, required=True, help="地面站 JSON：stationName，band 或 bands（取第一个，如 Q/Ka/Ku/C/V）")
    parser.add_argument("--data_dir", type=str, required=True, help="雷达数据目录（含 npz/bin）")
    # 模型根目录：Step2/Step3 的权重目录（step2 支持新旧模型切换）
    parser.add_argument("--model_dir", type=str, required=True, help="模型目录（Diffcast/NCN + BiLSTM + norm.npz）")
    parser.add_argument("--step2_model", type=str, default="diffcast", help="step2 模型切换：diffcast/new 或 ncn/old")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR_DEFAULT, help="结果 JSON 输出目录")
    parser.add_argument("--json_output_dir", type=str, default=JSON_OUTPUT_DIR_DEFAULT, help="填回程引后的 JSON 输出目录")
    parser.add_argument("--output_params_dir", type=str, default=OUTPUT_PARAMS_DIR_DEFAULT, help="运行结果摘要 JSON 输出目录")
    parser.add_argument("--results_dir", type=str, default=RESULTS_DIR_DEFAULT, help="预报与中间结果根目录，按日期存于 results_dir/YYYYMMDD")
    parser.add_argument("--cpu_count", type=int, default=4)
    parser.add_argument("--half_size", type=int, default=128)
    args = parser.parse_args()

    ref_path = os.path.abspath(args.ref_file) if args.ref_file else ""
    station_json_path = os.path.abspath(args.station_json)
    output_dir = os.path.abspath(args.output_dir)
    json_output_dir = os.path.abspath(args.json_output_dir)
    output_params_dir = os.path.abspath(args.output_params_dir)
    results_dir = os.path.abspath(args.results_dir)
    data_dir = os.path.abspath(args.data_dir)
    model_dir = os.path.abspath(args.model_dir)
    report_name = os.path.basename(station_json_path)
    report_path = os.path.join(output_params_dir, report_name)
    write_run_report(
        report_path,
        _build_run_report_payload(
            state=2,
            exit_code=-1,
            run_phase=RUN_PHASE_RUNNING,
            start_date="",
            forecast_time="",
            result_date_str="",
            result_time_iso="",
            station_json_path=station_json_path,
            atten_json_output=[],
            filled_json_output=[],
            error_message="",
        ),
    )

    print("=" * 60)
    print("[链路雨衰计算工具] 启动")
    print("  程引文件:", ref_path)
    print("  地面站JSON:", station_json_path)
    print("  雷达目录:", data_dir)
    print("  模型目录:", model_dir)
    print("  结果目录:", output_dir)
    print("  填回目录:", json_output_dir)
    print("  预报/中间:", results_dir)
    print("=" * 60)

    mode_info = _resolve_time_mode(ref_path, station_json_path)
    use_ref = mode_info["use_ref"]
    sat_lon = mode_info["sat_lon"]
    sat_lat = mode_info["sat_lat"]
    sat_alt = mode_info["sat_alt"]
    azel_list = mode_info["azel_list"]
    date_str = mode_info["date_str"]
    start_str = mode_info["start_str"]
    end_str = mode_info["end_str"]
    start_str_pre = mode_info["start_str_pre"]

    # 约定：step1 输出 data/YYYYMMDD，step2 输出 results/YYYYMMDD；step3 的 CSV 写入 jisuan/output/YYYYMMDD（不写回 data/results 源路径）
    step1_dir = data_dir if data_dir.rstrip(os.sep).endswith(date_str) else os.path.join(data_dir, date_str)
    work_dir = os.path.join(results_dir, date_str)
    os.makedirs(step1_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    output_dir = os.path.join(output_dir, date_str)
    json_output_dir = os.path.join(json_output_dir, date_str)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(json_output_dir, exist_ok=True)
    csv_output_dir = output_dir  # CREF/Atten CSV 写入 jisuan/output/日期，避免写入 data 或 results

    print("[2] 目录: step1_out =", step1_dir, ", work =", work_dir, ", csv/主结果 =", csv_output_dir)

    # 2) 解析地面站（每次只算一个频段，从 JSON 的 band 或 bands 取第一个）
    sta_name, lat, lon, alt, band = parse_station_json(station_json_path)
    print("[3] 地面站: id/站名 =", sta_name, ", 经纬高 = (", lat, ",", lon, ",", alt, "), 频段 =", band)

    # 3) 先查 results/YYYYMMDD 下是否已有预报文件；有则直接用，无则执行 step1+step2 生成
    forecast_nc = os.path.join(work_dir, f"CREF_PRE_{start_str_pre}_{sta_name}.nc")
    if os.path.isfile(forecast_nc):
        print("[4] 使用已有预报文件:", forecast_nc)
    else:
        # step1：雷达 -> 站点区域 NC，输出到 data/YYYYMMDD
        print("[4] Step1: 雷达 -> 站点区域 NC (save_dir =", step1_dir + ")")
        run_step1(
            data_dir=step1_dir,
            save_dir=step1_dir,
            start_str=start_str,
            end_str=end_str,
            sta_name=sta_name,
            center_lat=lat,
            center_lon=lon,
            cpu_count=args.cpu_count,
            half_size=args.half_size,
        )
        print("     Step1 完成.")
        # step2：从 data/YYYYMMDD 读 CREF nc，输出 CREF_PRE 到 results/YYYYMMDD
        print("[5] Step2: 短临预报 ->", work_dir, ", model =", args.step2_model)
        run_step2(
            model_dir=model_dir,
            data_dir=step1_dir,
            save_dir=work_dir,
            start_str=start_str,
            end_str=end_str,
            sta_name=sta_name,
            step2_model=args.step2_model,
        )
        print("     Step2 完成.")

    # 4) step3_1：沿链路 CREF -> CSV；CSV 写入 jisuan/output/日期（csv_output_dir），不写 data/results
    print("[6] Step3_1: 沿链路 CREF -> CSV (nc_root =", work_dir + ")")
    run_step3_1(
        nc_root=work_dir,
        save_dir=csv_output_dir,
        start_str=start_str,
        sta_name=sta_name,
        ref_file=ref_path if use_ref else None,
        cpu=args.cpu_count,
        n_pos=20,
        center_lat=lat,
        center_lon=lon,
        center_alt=alt,
        sat_lon=sat_lon if not use_ref else None,
        sat_lat=sat_lat if not use_ref else None,
        sat_alt=sat_alt if not use_ref else None,
    )
    print("     Step3_1 完成.")

    # 5) step3_2：雨衰预测；CSV 写入 jisuan/output/日期（csv_output_dir）
    print("[7] Step3_2: CREF CSV -> 38GHz 雨衰 CSV")
    run_step3_2(
        model_dir=model_dir,
        data_dir=csv_output_dir,
        save_dir=csv_output_dir,
        start_str=start_str,
        sta_name=sta_name,
        freq_ghz=MODEL_FREQ_GHZ,
    )
    print("     Step3_2 完成.")

    # 6) 汇总：读 38 GHz 雨衰，按当前 band 做 ITU 换算后填到 y2（CSV 在 output/日期）
    cref_csv = os.path.join(csv_output_dir, f"CREF_PRE_{start_str_pre}_{sta_name}.csv")
    atten_csv = os.path.join(csv_output_dir, f"Atten_PRE_{start_str_pre}_{sta_name}.csv")
    df_cref = pd.read_csv(cref_csv)
    df_atten = pd.read_csv(atten_csv)
    print("[8] 读取 CSV: CREF =", cref_csv, ", Atten =", atten_csv)

    n_row = min(len(df_cref), len(df_atten), len(azel_list))
    atten_38 = np.array([float(df_atten.iloc[i]["Atten"]) for i in range(n_row)])
    if "Elevation" in df_cref.columns:
        elevation = np.array([float(df_cref.iloc[i]["Elevation"]) for i in range(n_row)])
    else:
        elevation = np.full(n_row, 25.0)

    # 模型只有 38 GHz；当前频段 ≠ 38 GHz 时用 ITU 换算
    freq_ghz = BAND_FREQ_GHZ[band]
    if abs(freq_ghz - MODEL_FREQ_GHZ) < 0.1:
        atten_band = atten_38
        print("[9] 汇总: 有效点数 =", n_row, ", 频段 =", band, "(38GHz, 无需换算)")
    else:
        atten_band = scale_rain_attenuation_local(
            atten_38, MODEL_FREQ_GHZ, freq_ghz, elevation, pol_tilt_deg=45.0
        )
        atten_band = np.clip(atten_band, 0.0, None)
        print("[9] 汇总: 有效点数 =", n_row, ", 频段 =", band, "(", freq_ghz, "GHz, 由38GHz ITU换算)")

    results = _build_results_from_dataframes(df_cref, atten_band, azel_list, n_row)

    out = {
        "x": [r["time"] for r in results],
        "y1": [r["cref"] for r in results],
        "y2": [r["atten"] for r in results],
    }
    # 无程引模式：主结果命名为 开始时间_站点id_卫星经度_频段（频段即 Q/Ka/Ku/C/V）
    if use_ref:
        out_name = f"atten_result_{sta_name}_{start_str_pre}_{band}.json"
    else:
        sat_lon_tag = f"{float(sat_lon):.6f}".rstrip("0").rstrip(".")
        out_name = f"{start_str_pre}_{sta_name}_{sat_lon_tag}_{band}.json"
    out_path = os.path.join(output_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[10] 主结果已保存:", out_path)

    # 7) 填回程引文件：按程引的每行时间插值 cref/当前频段 atten，文件名末尾加 _频段
    ref_rows, json_out_path = _fill_ref_json_if_needed(
        ref_path, use_ref, results, start_str_pre, sta_name, band, json_output_dir
    )

    print("=" * 60)
    print("[链路雨衰计算工具] 完成. 主结果:", out_path)
    if json_out_path:
        print("      填回结果:", json_out_path)
    print("=" * 60)
    result_time_iso = datetime.strptime(start_str_pre, "%Y%m%d%H%M%S").strftime("%Y%m%dT%H%M%SZ")
    write_run_report(
        report_path,
        _build_run_report_payload(
            state=0,
            exit_code=0,
            run_phase=RUN_PHASE_DONE,
            start_date=start_str,
            forecast_time=start_str_pre,
            result_date_str=date_str,
            result_time_iso=result_time_iso,
            station_json_path=station_json_path,
            atten_json_output=[out_path],
            filled_json_output=[json_out_path] if json_out_path else [],
            error_message="",
            mode=MODE_REF if use_ref else MODE_NO_REF,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
