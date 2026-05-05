import argparse
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime, timedelta
import os, glob
from concurrent.futures import ThreadPoolExecutor, as_completed
from pyproj import Transformer
import json
import time
# 站点 file_codes / 经纬高由 run_ae 通过 --file_codes、--lat/--lon/--h 传入（来自 sta.json），不再依赖 stations_config

# ===============================================
# 地理坐标转换
# ===============================================
_geod2ecef = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
_ecef2geod = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)

def lonlat_to_ecef(lon, lat, h):
    x, y, z = _geod2ecef.transform(lon, lat, h)
    return np.array([x, y, z], float)

def ecef_to_lonlat(xyz):
    x, y, z = xyz
    return _ecef2geod.transform(float(x), float(y), float(z))


# ===============================================
# 根据星地经纬度、高度，计算射线与指定高度面的交点
# ===============================================
def find_point_on_line_at_height(lon_sta, lat_sta, h_sta, lon_sat, lat_sat, h_sat, 
                                 h_target_m=8000.0, rel_tol_m=1e-2, max_iter=60):
    Pg = lonlat_to_ecef(lon_sta, lat_sta, h_sta)
    Ps = lonlat_to_ecef(lon_sat, lat_sat, h_sat)
    return _point_on_line_at_height_ecef(Pg, Ps, h_target_m, rel_tol_m, max_iter)


def _point_on_line_at_height_ecef(Pg, Ps, h_target_m=8000.0, rel_tol_m=1e-2, max_iter=60):
    """已知 ECEF 站/星点，求连线上高度为 h_target_m 的点，避免重复 ECEF 转换。"""
    d = np.asarray(Ps, float) - np.asarray(Pg, float)

    def height_at(t):
        lon, lat, h = ecef_to_lonlat(Pg + t * d)
        return h

    h0 = height_at(0.0)
    h1 = height_at(1.0)
    t_low, t_high = (0.0, 1.0) if (h0 < h1) else (1.0, 0.0)
    h_low = height_at(t_low)
    h_high = height_at(t_high)
    for _ in range(max_iter):
        t_mid = 0.5 * (t_low + t_high)
        h_mid = height_at(t_mid)
        if abs(h_mid - h_target_m) <= rel_tol_m:
            lon, lat, h = ecef_to_lonlat(Pg + t_mid * d)
            return lon, lat, h, t_mid
        if (h_mid - h_target_m) * (h_low - h_target_m) <= 0:
            t_high, h_high = t_mid, h_mid
        else:
            t_low, h_low = t_mid, h_mid
    t_final = 0.5 * (t_low + t_high)
    lon, lat, h = ecef_to_lonlat(Pg + t_final * d)
    return lon, lat, h, t_final


def enu_to_ecef_direction(lon_deg, lat_deg, e, n, u):
    """
    将ENU局部坐标系的方向向量转换为ECEF坐标系的方向向量
    """
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    
    sin_lon = np.sin(lon)
    cos_lon = np.cos(lon)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    
    # ENU到ECEF的旋转矩阵
    R = np.array([
        [-sin_lon,           cos_lon,            0       ],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat ],
        [cos_lat * cos_lon,  cos_lat * sin_lon,  sin_lat ]
    ])
    
    enu_vec = np.array([e, n, u])
    ecef_vec = R.T @ enu_vec  # 转置矩阵乘以ENU向量
    
    return ecef_vec

def az_to_direction(azimuth_deg, elevation_deg):
    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)
    
    cos_el = np.cos(el)
    sin_el = np.sin(el)
    
    e = cos_el * np.sin(az)  
    n = cos_el * np.cos(az)  
    u = sin_el               
    
    return e, n, u


def sat_pos_to_azel(lon_sta, lat_sta, h_sta, lon_sat, lat_sat, h_sat):
    """
    由站点和卫星的经纬度高，计算从站点指向卫星的方位角、仰角（度）。
    方位角：北为 0°，东为 90°，顺时针。
    仰角：水平为 0°，天顶为 90°。
    """
    Pg = lonlat_to_ecef(lon_sta, lat_sta, h_sta)
    Ps = lonlat_to_ecef(lon_sat, lat_sat, h_sat)
    d = np.asarray(Ps, float) - np.asarray(Pg, float)
    x, y, z = d[0], d[1], d[2]
    lon_rad = np.radians(lon_sta)
    lat_rad = np.radians(lat_sta)
    sl = np.sin(lon_rad)
    cl = np.cos(lon_rad)
    sb = np.sin(lat_rad)
    cb = np.cos(lat_rad)
    # ECEF -> ENU at station
    e = -sl * x + cl * y
    n = -sb * cl * x - sb * sl * y + cb * z
    u = cb * cl * x + cb * sl * y + sb * z
    horiz = np.sqrt(e * e + n * n)
    azimuth_rad = np.arctan2(e, n)   # 北=0, 东=90
    elevation_rad = np.arctan2(u, horiz) if horiz > 1e-10 else 0.0
    return np.degrees(azimuth_rad), np.degrees(elevation_rad)

# ===============================================
# 根据站点位置和天线指向角度，计算射线与指定高度面的交点
# ===============================================
def find_point_at_height_by_azel(lon_sta, lat_sta, h_sta, azimuth_deg, elevation_deg, 
                                 h_target_m=8000.0, max_range_m=1e7, rel_tol_m=1e-2, 
                                 max_iter=60):
    Pg = lonlat_to_ecef(lon_sta, lat_sta, h_sta)
    e, n, u = az_to_direction(azimuth_deg, elevation_deg)
    d_unit = enu_to_ecef_direction(lon_sta, lat_sta, e, n, u)
    
    # 沿射线的点: P(s) = Pg + s * d_unit, s为距离(米)
    def height_at(s):
        point = Pg + s * d_unit
        lon, lat, h = ecef_to_lonlat(point)
        return h
    
    if elevation_deg <= 0:
        raise ValueError("仰角必须大于0才能到达更高的高度")
    
    h0 = height_at(0.0)
    if h_target_m < h0:
        raise ValueError(f"目标高度 {h_target_m}m 低于站点高度 {h0:.1f}m")
    

    # distance ≈ (h_target - h_sta) / sin(elevation)
    el_rad = np.radians(elevation_deg)
    estimated_dist = (h_target_m - h_sta) / np.sin(el_rad)
    s_high = min(estimated_dist * 2, max_range_m)  # 搜索上界
    
    s_low = 0.0
    h_low = height_at(s_low)
    h_high = height_at(s_high)
    
    while h_high < h_target_m and s_high < max_range_m:
        s_high *= 2
        h_high = height_at(s_high)
    
    # 二分法搜索
    for _ in range(max_iter):
        s_mid = 0.5 * (s_low + s_high)
        h_mid = height_at(s_mid)
        
        if abs(h_mid - h_target_m) <= rel_tol_m:
            point = Pg + s_mid * d_unit
            lon, lat, h = ecef_to_lonlat(point)
            return lon, lat, h, s_mid
        
        if h_mid < h_target_m:
            s_low, h_low = s_mid, h_mid
        else:
            s_high, h_high = s_mid, h_mid
    
    # fallback
    s_final = 0.5 * (s_low + s_high)
    point = Pg + s_final * d_unit
    lon, lat, h = ecef_to_lonlat(point)
    return lon, lat, h, s_final

# =======================================
# 新增代码
# =======================================
def compute_link_weather_index(use_ae, cref_da, Now, lon_sta, lat_sta, h_sta, 
                               coord_sat, tropo_top_m=8000.0, 
                               melting_layer_m=4500.0, n_samples=20):
    """
    计算一个综合指数 (LWI)
    
    LWI 考虑：
    1. 路径上的最大反射率（最坏情况）
    2. 加权平均反射率（考虑融化层）
    3. 降水覆盖比例
    """
     
    # ========= 1. 沿路径采样 ========= #
    heights = np.linspace(max(h_sta, 1000), tropo_top_m, n_samples)

    if not use_ae:
        lon_sat, lat_sat, h_sat = coord_sat
        Pg = lonlat_to_ecef(lon_sta, lat_sta, h_sta)
        Ps = lonlat_to_ecef(lon_sat, lat_sat, h_sat)

    lats_list = []
    lons_list = []
    heights_actual_list = []
    for h_target in heights:
        try:
            if use_ae:
                az_deg, el_deg = coord_sat
                lon_p, lat_p, h_actual, _ = find_point_at_height_by_azel(
                    lon_sta, lat_sta, h_sta,
                    az_deg, el_deg,
                    h_target_m=h_target
                )
            else:
                lon_p, lat_p, h_actual, _ = _point_on_line_at_height_ecef(
                    Pg, Ps, h_target_m=h_target
                )
            lats_list.append(lat_p)
            lons_list.append(lon_p)
            heights_actual_list.append(h_actual)
        except Exception:
            lats_list.append(np.nan)
            lons_list.append(np.nan)
            heights_actual_list.append(h_target)

    lats = np.array(lats_list, dtype=float)
    lons = np.array(lons_list, dtype=float)
    heights_actual = np.array(heights_actual_list, dtype=float)
    valid = ~(np.isnan(lats) | np.isnan(lons))

    cref_slice = cref_da.sel(time=Now, method="nearest")
    if np.any(valid):
        interp_result = cref_slice.interp(
            lat=xr.DataArray(lats[valid]),
            lon=xr.DataArray(lons[valid]),
            method="linear",
        )
        ref_values = np.zeros(n_samples, dtype=float)
        ref_values[valid] = np.nan_to_num(
            interp_result.values, nan=0.0, posinf=0.0, neginf=0.0
        )
        ref_values = np.where(ref_values < 0, 0.0, ref_values)
    else:
        ref_values = np.zeros(n_samples, dtype=float)
    
    # ========= 2. 计算各项指标 ========= # 
    # 2.1 路径最大反射率
    path_max = np.max(ref_values)
    

    # 2.2 加权平均
    sigma = 2000.0
    weights = np.exp(-0.5 * ((heights_actual - melting_layer_m) / sigma) ** 2)
    weights /= weights.sum()
    
    z_linear = np.where(ref_values > 0, 10 ** (ref_values / 10), 1e-10)
    weighted_z = np.sum(z_linear * weights)
    weighted_ref = 10 * np.log10(weighted_z) if weighted_z > 1e-9 else 0.0
    
    # 2.3 降水覆盖比例 
    precip_threshold = 10.0
    coverage = np.sum(ref_values > precip_threshold) / len(ref_values)
    
    # 2.4 强降水比例
    heavy_threshold = 35.0
    heavy_coverage = np.sum(ref_values > heavy_threshold) / len(ref_values)
    
    # ========= 3. 计算路径长度 ========= #
    if use_ae:
        _az_deg, el_deg = coord_sat
        elevation_rad = np.deg2rad(el_deg)
    else:
        link_vec = np.asarray(Ps, float) - np.asarray(Pg, float)
        horizontal = np.sqrt(link_vec[0]**2 + link_vec[1]**2)
        elevation_rad = np.arctan2(link_vec[2], horizontal)
        
    # 降雨区路径长度
    rain_height = tropo_top_m - h_sta  
    if elevation_rad > 0.01:
        rain_path_km = (rain_height / 1000.0) / np.sin(elevation_rad)
    else:
        rain_path_km = 0.0
    
    # ========= 4. 计算综合指数 (LWI) ========= # 
    a, b, c = 0.4, 0.4, 0.2
    coverage_factor = 1.0 + coverage  # 1.0 ~ 2.0

    if os.environ.get("SLX_VERBOSE", ""):
        print("path_max, weighted_ref, coverage:", path_max, weighted_ref, coverage)
    LWI = (a * path_max + b * weighted_ref) * (1 + c * coverage)
    
    return LWI


def _compute_path_sample_points(use_ae, lon_sta, lat_sta, h_sta, coord_sat,
                                tropo_top_m=8000.0, n_samples=20):
    """
    GEO 用：只算一次路径上的 (lat, lon) 及高度、仰角，不读 CREF。
    返回 (lat_lon_list, heights_actual, elevation_rad)，供后续各时间步仅做插值+LWI。
    """
    heights = np.linspace(max(h_sta, 1000), tropo_top_m, n_samples)
    lat_lon_list = []
    heights_actual = []
    if not use_ae:
        lon_sat, lat_sat, h_sat = coord_sat
        Pg = lonlat_to_ecef(lon_sta, lat_sta, h_sta)
        Ps = lonlat_to_ecef(lon_sat, lat_sat, h_sat)
    else:
        el_deg = coord_sat[1]
    for h_target in heights:
        try:
            if use_ae:
                az_deg, el_deg = coord_sat
                lon_p, lat_p, h_actual, _ = find_point_at_height_by_azel(
                    lon_sta, lat_sta, h_sta, az_deg, el_deg, h_target_m=h_target
                )
            else:
                lon_p, lat_p, h_actual, _ = _point_on_line_at_height_ecef(
                    Pg, Ps, h_target_m=h_target
                )
            lat_lon_list.append((lat_p, lon_p))
            heights_actual.append(h_actual)
        except Exception:
            lat_lon_list.append((np.nan, np.nan))
            heights_actual.append(h_target)
    heights_actual = np.array(heights_actual)
    if use_ae:
        elevation_rad = np.deg2rad(el_deg)
    else:
        link_vec = np.asarray(Ps, float) - np.asarray(Pg, float)
        horizontal = np.sqrt(link_vec[0]**2 + link_vec[1]**2)
        elevation_rad = np.arctan2(link_vec[2], horizontal)
    return lat_lon_list, heights_actual, elevation_rad


def _compute_lwi_from_ref(ref_values, heights_actual, elevation_rad, h_sta,
                          tropo_top_m=8000.0, melting_layer_m=4500.0):
    """由路径上的反射率序列计算 LWI，不重复算路径几何。"""
    ref_values = np.asarray(ref_values, float)
    ref_values = np.where(np.isnan(ref_values) | (ref_values < 0), 0.0, ref_values)
    path_max = np.max(ref_values)
    sigma = 2000.0
    weights = np.exp(-0.5 * ((heights_actual - melting_layer_m) / sigma) ** 2)
    weights /= weights.sum()
    z_linear = np.where(ref_values > 0, 10 ** (ref_values / 10), 1e-10)
    weighted_z = np.sum(z_linear * weights)
    weighted_ref = 10 * np.log10(weighted_z) if weighted_z > 1e-9 else 0.0
    precip_threshold = 10.0
    coverage = np.sum(ref_values > precip_threshold) / len(ref_values)
    a, b, c = 0.4, 0.4, 0.2
    LWI = (a * path_max + b * weighted_ref) * (1 + c * coverage)
    return float(LWI)


# =======================================
# 单时间 worker
# =======================================
def worker_compute_one_time(args):
    use_ae, cref_da, Now, lon_sta, lat_sta, hgt_sta, coord_sat, h_target, params  = args
    try:
        use_ci = True 
        if use_ci:
            v = compute_link_weather_index(
                use_ae, cref_da, Now,
                lon_sta, lat_sta, hgt_sta,
                coord_sat,
                **params
            )
        else:
            lon_targ, lat_targ, *_ = find_point_on_line_at_height(
                lon_sta, lat_sta, hgt_sta,
                coord_sat,
                h_target
            )
            
            # 注意后期屏蔽
            lat_targ = lat_sta
            lon_targ = lon_sta

            # 对时间与空间插值 （cref_da 具有 time, lat, lon）
            v = cref_da.sel(time=Now, method="nearest").interp(
                lat=lat_targ, lon=lon_targ, method="linear"
            ).values
        
        return (Now, float(v))
    except Exception:  # [Sonar][BUG] 避免裸 except
        return (Now, np.nan)


def _worker_compute_one_time_geo(args):
    """GEO 专用：路径已预计算，只做时间维插值 + LWI。整路径一次向量化插值替代逐点 interp。"""
    cref_da, Now, lat_lon_list, heights_actual, elevation_rad, h_sta, params = args
    try:
        cref_slice = cref_da.sel(time=Now, method="nearest")
        lats = np.array([lat_p for (lat_p, _) in lat_lon_list], dtype=float)
        lons = np.array([lon_p for (_, lon_p) in lat_lon_list], dtype=float)
        valid = ~(np.isnan(lats) | np.isnan(lons))
        if np.any(valid):
            interp_result = cref_slice.interp(
                lat=xr.DataArray(lats[valid]),
                lon=xr.DataArray(lons[valid]),
                method="linear",
            )
            ref_values = np.zeros(len(lats), dtype=float)
            ref_values[valid] = np.nan_to_num(
                interp_result.values, nan=0.0, posinf=0.0, neginf=0.0
            )
            ref_values = np.where(ref_values < 0, 0.0, ref_values)
        else:
            ref_values = np.zeros(len(lats), dtype=float)
        LWI = _compute_lwi_from_ref(
            ref_values.tolist(), heights_actual, elevation_rad, h_sta,
            tropo_top_m=params.get("tropo_top_m", 12000.0),
            melting_layer_m=params.get("melting_layer_m", 5000.0),
        )
        return (Now, float(LWI))
    except Exception:
        return (Now, np.nan)


# =======================================
# 并行外层函数
# =======================================
def _parse_feature_time(t_str):
    """解析 GeoJSON 中 properties.t 为 datetime（无时区）。"""
    if not t_str:
        return None
    try:
        s = str(t_str).replace("Z", "").replace("+00:00", "").strip()
        if "T" in s:
            return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")
        return datetime.strptime(s[:15], "%Y%m%d%H%M%S")
    except Exception:
        return None


def _resolve_now(feature_times, start_time, idx):
    """[Sonar][复杂度] 抽离时间步选择逻辑，避免重复分支。"""
    if feature_times is not None and idx < len(feature_times) and feature_times[idx] is not None:
        return feature_times[idx]
    return start_time + timedelta(minutes=6 * idx)


def compute_station_cref_parallel(use_ae, lon_sta, lat_sta, hgt_sta, coord_sat_list,
                                  h_target_m, start_time, nc_root, max_workers,
                                  save_path, nsteps, params=None, feature_times=None, sta_name=None,
                                  cref_da=None):
    """
    并行计算链路天气指标。
    feature_times: 若为 list[datetime]，则第 i 个点用 feature_times[i] 取 NC 最近时间；否则用 start_time + i*6min。
    sta_name: 用于 NC 文件名，若未传则用全局 args.sta_name。
    cref_da: 若传入已打开的 CREF DataArray，则不再打开 NC（同站多 JSON 时复用，加速）。
    """
    if params is None:
        params = {
            'tropo_top_m': 12000.0,
            'melting_layer_m': 5000.0,
            'n_samples': 50
        }
    _sta = sta_name if sta_name is not None else getattr(args, "sta_name", None)
    if _sta is None:
        raise ValueError("sta_name required for NC path")

    # ---- 打开NC文件（或使用传入的 cref_da，同站多 JSON 时只开一次）----
    if cref_da is not None:
        pass  # 调用方已传入，直接使用
    else:
        start_str = start_time.strftime("%Y%m%d%H%M%S")
        nc_file = os.path.join(nc_root, f"CREF_PRE_{start_str}_{_sta}.nc")
        if not os.path.exists(nc_file):
            raise FileNotFoundError(f"{nc_file} not found")
        ds = xr.open_dataset(nc_file)
        cref_da = ds["CREF"]   # shape: (time, lat, lon)

    is_geo = not params.get("is_low", False)
    tropo = params.get("tropo_top_m", 12000.0)
    n_samp = params.get("n_samples", 50)

    if is_geo and coord_sat_list and nsteps > 0:
        # GEO：星位置不变，路径只算一次，各时间步仅插值 cref + 算 LWI
        coord_sat = coord_sat_list[0]
        lat_lon_list, heights_actual, elevation_rad = _compute_path_sample_points(
            use_ae, lon_sta, lat_sta, hgt_sta, coord_sat, tropo_top_m=tropo, n_samples=n_samp
        )
        tasks_geo = []
        for i in range(nsteps):
            Now = _resolve_now(feature_times, start_time, i)
            tasks_geo.append((
                cref_da, Now, lat_lon_list, heights_actual, elevation_rad, hgt_sta, params
            ))
        n_workers = min(max_workers, len(tasks_geo)) or 1
        results = []
        with ThreadPoolExecutor(max_workers=n_workers) as exe:
            futures = [exe.submit(_worker_compute_one_time_geo, t) for t in tasks_geo]
            for f in as_completed(futures):
                results.append(f.result())
    else:
        # LOW 或未标记 GEO：每时间步独立算路径 + LWI（原逻辑）
        tasks = []
        for i in range(nsteps):
            Now = _resolve_now(feature_times, start_time, i)
            tasks.append((
                use_ae,
                cref_da,
                Now,
                lon_sta, lat_sta, hgt_sta,
                coord_sat_list[i],
                h_target_m,
                params
            ))
        n_workers = min(max_workers, len(tasks)) or 1
        results = []
        with ThreadPoolExecutor(max_workers=n_workers) as exe:
            futures = [exe.submit(worker_compute_one_time, t) for t in tasks]
            for f in as_completed(futures):
                results.append(f.result())

    # ---- 整理结果 ----
    results.sort(key=lambda x: x[0])
    times = [t[0].strftime("%Y-%m-%dT%H:%M:%S") for t in results]
    values = [t[1] for t in results]

    df = pd.DataFrame({"Time": times, "CREF": values})

    if save_path:
        df.to_csv(save_path, index=False)
        print("Saved:", save_path)

    return df


# =======================================
# 主函数
# =======================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    # 需要传入的参数: CREF nc文件、json文件、输出结果保存目录、开始时间
    # CPU使用数量、位置点数、目标高度、地面站点名、是否使用json文件
    parser.add_argument("--nc_root", type=str, required=True, help="CREF nc files directory")
    parser.add_argument("--json_dir", type=str, nargs="+", required=True, help="json file path(s); multiple = same station batch, NC opened once")
    parser.add_argument("--save_dir", type=str, required=True, help="directory to save output csv")
    parser.add_argument("--start_str", type=str, required=True, help="start time YYYYmmddHHMM")
    parser.add_argument("--cpu", type=int, required=True, help="number of CPUs to use")
    parser.add_argument("--n_pos", type=int, default=20, help="number of satellite positions")
    parser.add_argument("--target_h", type=float, default=8000, help="target height in meters")
    parser.add_argument("--sta_name", type=str, required=True,  help="Station name")
    parser.add_argument("--satellite", type=str, default=None, help="Satellite name for CSV output (e.g. FY3D), optional")
    parser.add_argument("--low_satellite", action="store_true", help="LEO/low orbit: use all features, per-feature time, nearest NC time")
    parser.add_argument("--use_json", action="store_true", help="use json files")
    parser.add_argument("--use_ae", action="store_true", help="use azimuth/elevation")
    parser.add_argument("--file_codes", type=str, default="", help="空格分隔的 file_codes，用于校验 GeoJSON stationId（由 run_ae 从 sta.json 传入）")
    parser.add_argument("--lat", type=float, default=None, help="站点纬度（非 use_json 时必填）")
    parser.add_argument("--lon", type=float, default=None, help="站点经度（非 use_json 时必填）")
    parser.add_argument("--alt", type=float, default=None, help="站点高度 m（非 use_json 时必填）")

    args = parser.parse_args()
    t0 = time.perf_counter()   # 开始计时

    json_paths = args.json_dir if isinstance(args.json_dir, list) else [args.json_dir]

    if args.use_json:
        start = datetime.strptime(args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1)
        start_str_pre = start.strftime("%Y%m%d%H%M%S")
        # 同站多 JSON 时只打开 NC 一次，显著加速
        cref_da_shared = None
        ds_shared = None
        if len(json_paths) > 1:
            nc_file = os.path.join(args.nc_root, f"CREF_PRE_{start_str_pre}_{args.sta_name}.nc")
            if os.path.exists(nc_file):
                ds_shared = xr.open_dataset(nc_file)
                cref_da_shared = ds_shared["CREF"]

        for json_path in json_paths:
            with open(json_path, 'r', encoding='utf-8') as f:
                geo_data = json.load(f)
            json_station_code = geo_data.get('stationId') or geo_data.get('station_id', '')
            allowed_codes = tuple(s.strip() for s in (args.file_codes or "").split() if s.strip())
            if not allowed_codes:
                raise ValueError("--use_json 时必须传入 --file_codes（由 run_ae 从 sta.json 传入）")
            if json_station_code not in allowed_codes:
                raise ValueError(
                    f"JSON station mismatch: file has stationId={json_station_code!r}, "
                    f"but run is for sta_name={args.sta_name} (allowed: {allowed_codes})."
                )

            test_mode = False
            if test_mode:
                if args.lat is None or args.lon is None or args.alt is None:
                    raise ValueError("test_mode 时需传入 --lat --lon --alt")
                lon_sta, lat_sta, h_sta = args.lon, args.lat, args.alt
                coord_sat_list = geo_data['azi_ele'][:20]
            else:
                lat_sta = geo_data['lat']
                lon_sta = geo_data['lon']
                h_sta = geo_data['alt']
                sat_name = geo_data.get('satelliteId', '')
                features = geo_data['features']
                time_list = []
                coord_sat_list = []
                for feature in features:
                    properties = feature['properties']
                    geometry = feature['geometry']
                    t_val = properties['t']
                    coordinates = geometry['coordinates']
                    time_list.append(t_val)
                    lon_sat, lat_sat, h_sat = float(coordinates[0]), float(coordinates[1]), float(coordinates[2])
                    # 直接用站–星经纬度，不转方位角/俯仰角
                    coord_sat_list.append((lon_sat, lat_sat, h_sat))

            is_low = (geo_data.get('satelliteType') == 'LOW')
            satellite = sat_name if not test_mode else args.satellite
            if satellite:
                output_file = f"CREF_PRE_{start_str_pre}_{args.sta_name}_{satellite}.csv"
            else:
                output_file = f"CREF_PRE_{start_str_pre}_{args.sta_name}.csv"
            save_path = os.path.join(args.save_dir, output_file)
            if not coord_sat_list:
                raise ValueError(f"JSON has no features: {json_path}")
            if is_low:
                nsteps = len(coord_sat_list)
                feature_times = [_parse_feature_time(t) for t in time_list]
                for i in range(nsteps):
                    if feature_times[i] is None:
                        feature_times[i] = start + timedelta(minutes=6 * i)
            else:
                nsteps = min(args.n_pos, len(coord_sat_list))
                feature_times = None

            df = compute_station_cref_parallel(
                use_ae=False,
                lon_sta=lon_sta,
                lat_sta=lat_sta,
                hgt_sta=h_sta,
                coord_sat_list=coord_sat_list,
                h_target_m=args.target_h,
                start_time=start,
                nc_root=args.nc_root,
                max_workers=args.cpu,
                save_path=save_path,
                nsteps=nsteps,
                feature_times=feature_times,
                sta_name=args.sta_name,
                cref_da=cref_da_shared
            )

            df['Time'] = df['Time'].astype(str)
            for i, feature in enumerate(geo_data['features']):
                if i >= len(df):
                    break
                feature['properties']['Time'] = df.loc[i, 'Time']
                feature['properties']['CREF'] = float(df.loc[i, 'CREF'])

        if ds_shared is not None:
            ds_shared.close()

    else:
        if args.lat is None or args.lon is None or args.alt is None:
            raise ValueError("未使用 --use_json 时必须传入 --lat --lon --alt（由 run_ae 从 sta.json 传入）")
        lon_sta = args.lon
        lat_sta = args.lat
        h_sta = args.alt

        if args.sta_name in ('Tongchuan', 'Xiongan', 'Jiamusi'):
            lon_sat_list = [152.8]  * 20
            lat_sat_list = [0] * 20
            hgt_sat = 35786000.0      
        elif args.sta_name in ('Kashi', 'Lasa'):
            lon_sat_list = [33.5]  * 20
            lat_sat_list = [0] * 20
            hgt_sat = 35786000.0   
        else: # 其他站点需要进一步对应修改
            lon_sat_list = [33.5]  * 20
            lat_sat_list = [0] * 20
            hgt_sat = 35786000.0               

        coord_sat_list = [[lon, lat, hgt_sat] for lon, lat in zip(lon_sat_list, lat_sat_list)]
            

        start = datetime.strptime(args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1)
        start_str_pre = start.strftime("%Y%m%d%H%M%S") 
        
        # 若有 satellite 则命名为 站点_卫星
        if args.satellite:
            output_file = f"CREF_PRE_{start_str_pre}_{args.sta_name}_{args.satellite}.csv"
        else:
            output_file = f"CREF_PRE_{start_str_pre}_{args.sta_name}.csv"
        save_path = os.path.join(args.save_dir, output_file)

        df = compute_station_cref_parallel(
            use_ae=args.use_ae,
            lon_sta=lon_sta,
            lat_sta=lat_sta,
            hgt_sta=h_sta,
            coord_sat_list=coord_sat_list,
            h_target_m=args.target_h,
            start_time=start,
            nc_root=args.nc_root,
            max_workers=args.cpu,
            save_path=save_path,
            nsteps=args.n_pos
        )

    t1 = time.perf_counter()   # 结束计时

    print(f"提取星地链路的雷达反射率预测值总耗时: {t1 - t0:.2f} 秒")

