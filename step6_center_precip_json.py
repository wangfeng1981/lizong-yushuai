import argparse
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import xarray as xr

TIME_FMT_ISO = "%Y-%m-%dT%H:%M:%S"  # [Sonar][重复字面量]


def dbz_to_rain_mm_per_h(dbz):
    """
    将 dBZ 转为雨强(mm/h)，采用常见 Marshall-Palmer 关系:
      Z = 200 * R^1.6,  dBZ = 10*log10(Z)
    """
    dbz = np.asarray(dbz, dtype=np.float64)
    z = np.power(10.0, dbz / 10.0)
    r = np.power(np.maximum(z / 200.0, 0.0), 1.0 / 1.6)
    r = np.where(dbz > 0, r, 0.0)
    return r


def rain_to_level(prec):
    """
    按用户给定等级表换算 WF 等级:
      0.0 -> 0
      0.2~2.9 -> 1
      3.0~8.9 -> 2
      9.0~17.9 -> 3
      >=18.0 -> 4
    """
    p = float(prec)
    if p < 0.2:
        return 0
    if p < 3.0:
        return 1
    if p < 9.0:
        return 2
    if p < 18.0:
        return 3
    return 4


def _to_str_time(t):
    # 统一输出 ISO 字符串（无时区后缀，匹配现有示例）
    if isinstance(t, np.datetime64):
        return np.datetime_as_string(t, unit="s").replace("T", "T")
    if hasattr(t, "strftime"):
        return t.strftime(TIME_FMT_ISO)
    return str(t)


def _parse_time_to_dt(s):
    return datetime.strptime(s, TIME_FMT_ISO)


def _build_station_name(sta_id, prefix):
    return f"{prefix}{sta_id}" if prefix else sta_id


def _load_station_latlon(stations_json):
    with open(stations_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    mapping = {}
    for s in data.get("stations", []):
        sid = s.get("id")
        if not sid:
            continue
        if "lat" not in s or "lon" not in s:
            continue
        mapping[str(sid)] = (float(s["lat"]), float(s["lon"]))
    return mapping


def _extract_point_cref(ds, lat, lon):
    # 优先线性插值，若边界/缺测导致 NaN，再回退最近邻
    da = ds["CREF"]
    interp = da.interp(lat=float(lat), lon=float(lon), method="linear")
    vals = np.asarray(interp.values, dtype=np.float64)
    if np.any(np.isnan(vals)):
        nearest = da.sel(lat=float(lat), lon=float(lon), method="nearest")
        vals = np.asarray(nearest.values, dtype=np.float64)
    return vals


def process_one_nc(nc_path, out_json_path, sta_id, station_prefix, sta_lat, sta_lon):
    ds = xr.open_dataset(nc_path)
    try:
        if "CREF" not in ds.variables:
            raise ValueError(f"{nc_path} 中没有变量 CREF")
        center_cref = _extract_point_cref(ds, sta_lat, sta_lon)
        if center_cref.ndim != 1:
            raise ValueError(f"{nc_path} 按经纬度提取后维度异常: {center_cref.shape}")
        t_len = center_cref.shape[0]
        center_rain = dbz_to_rain_mm_per_h(center_cref)

        time_values = ds["time"].values if "time" in ds.coords else np.arange(t_len)
        records = []
        for i in range(t_len):
            records.append(
                {
                    "time": _to_str_time(time_values[i]),
                    "cref_dbz": float(center_cref[i]) if np.isfinite(center_cref[i]) else 0.0,
                    "rain_mm_h": float(center_rain[i]),
                }
            )

        if records:
            first_pred_dt = _parse_time_to_dt(records[0]["time"])
            produce_dt = first_pred_dt - timedelta(minutes=6)
        else:
            produce_dt = datetime.now(timezone.utc).replace(tzinfo=None)
        now_pre = []
        for rec in records:
            prec = round(float(rec["rain_mm_h"]), 1)
            level = rain_to_level(prec)
            now_pre.append(
                {
                    "predictTime": rec["time"],
                    "prec": prec,
                    "level": level,
                }
            )

        out = {
            "stationName": _build_station_name(sta_id, station_prefix),
            "produceTime": produce_dt.strftime(TIME_FMT_ISO),
            "nowPre": now_pre,
        }
        os.makedirs(os.path.dirname(out_json_path) or ".", exist_ok=True)  # [Sonar][BUG] 兼容仅文件名场景
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=4)
    finally:
        ds.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="results/<yyyymmdd> 目录")
    parser.add_argument("--forecast_time", required=True, help="YYYYmmddHHMMSS")
    parser.add_argument("--date_str", required=True, help="YYYYmmdd，输出子目录为 cref_output/<date_str>/")
    parser.add_argument("--output_root", required=True, help="输出根目录，如 /data/.../cref_output")
    parser.add_argument("--stations", nargs="+", required=True, help="站点 ID 列表")
    parser.add_argument("--stations_json", required=True, help="输入参数 JSON，读取 stations[].id/lat/lon")
    parser.add_argument("--station_prefix", default="", help="stationName 前缀")
    args = parser.parse_args()

    out_dir = os.path.join(args.output_root, args.date_str)
    os.makedirs(out_dir, exist_ok=True)

    station_latlon = _load_station_latlon(args.stations_json)

    ok = 0
    miss = 0
    for sta in args.stations:
        nc_name = f"CREF_PRE_{args.forecast_time}_{sta}.nc"
        nc_path = os.path.join(args.input_dir, nc_name)
        out_name = os.path.splitext(nc_name)[0] + ".json"
        out_json_path = os.path.join(out_dir, out_name)
        if not os.path.isfile(nc_path):
            print(f"[Step6] 跳过(缺失): {nc_path}")
            miss += 1
            continue
        if sta not in station_latlon:
            print(f"[Step6] 跳过(无站点经纬度): {sta}")
            miss += 1
            continue
        sta_lat, sta_lon = station_latlon[sta]
        process_one_nc(
            nc_path=nc_path,
            out_json_path=out_json_path,
            sta_id=sta,
            station_prefix=args.station_prefix,
            sta_lat=sta_lat,
            sta_lon=sta_lon,
        )
        print(f"[Step6] 写出: {out_json_path}")
        ok += 1

    print(f"[Step6] 完成: 成功 {ok}, 缺失 {miss}, 输出目录 {out_dir}")


if __name__ == "__main__":
    main()
