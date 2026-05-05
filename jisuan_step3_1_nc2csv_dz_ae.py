import argparse
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime, timedelta
import os, glob
from concurrent.futures import ProcessPoolExecutor, as_completed
from pyproj import Transformer
import json
import time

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
    d = Ps - Pg

    def height_at(t):
        lon, lat, h = ecef_to_lonlat(Pg + t * d)
        return h

    h0 = height_at(0.0)
    h1 = height_at(1.0)

    t_low, t_high = (0.0, 1.0) if (h0 < h1) else (1.0, 0.0)
    h_low = height_at(t_low)
    h_high = height_at(t_high)

    h_min = min(h_low, h_high)
    h_max = max(h_low, h_high)
    if not (h_min <= h_target_m <= h_max):
        # 数值误差下允许轻微越界，避免主流程因几何边界抖动而失败
        if abs(h_target_m - h_min) <= rel_tol_m:
            h_target_m = h_min
        elif abs(h_target_m - h_max) <= rel_tol_m:
            h_target_m = h_max
        else:
            raise ValueError(
                f"目标高度 {h_target_m}m 不在站星连线高度范围内: "
                f"[{h_min:.1f}, {h_max:.1f}]"
            )

    for _ in range(max_iter):
        t_mid = 0.5 * (t_low + t_high)
        h_mid = height_at(t_mid)
        if abs(h_mid - h_target_m) <= rel_tol_m:
            lon, lat, h = ecef_to_lonlat(Pg + t_mid * d)
            return lon, lat, h, t_mid

        if (h_mid - h_target_m) * (h_low - h_target_m) <= 0:
            t_high = t_mid
        else:
            t_low, h_low = t_mid, h_mid

    # fallback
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
        if abs(h_target_m - h0) <= rel_tol_m:
            h_target_m = h0
        else:
            raise ValueError(f"目标高度 {h_target_m}m 低于站点高度 {h0:.1f}m")
    

    # distance ≈ (h_target - h_sta) / sin(elevation)
    el_rad = np.radians(elevation_deg)
    estimated_dist = (h_target_m - h_sta) / np.sin(el_rad)
    s_high = min(estimated_dist * 2, max_range_m)  # 搜索上界

    if s_high <= 0:
        raise ValueError(f"无法为目标高度 {h_target_m}m 构造有效搜索区间")

    s_low = 0.0
    h_low = height_at(s_low)
    h_high = height_at(s_high)

    while h_high < h_target_m and s_high < max_range_m:
        s_high = min(s_high * 2, max_range_m)
        h_high = height_at(s_high)

    if h_high < h_target_m:
        raise ValueError(
            f"在最大搜索距离 {max_range_m}m 内无法到达目标高度 {h_target_m}m"
        )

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
    
    cref_slice = cref_da.sel(time=Now, method="nearest")
    path_data = []
    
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
                lon_sat, lat_sat, h_sat = coord_sat
                lon_p, lat_p, h_actual, _ = find_point_on_line_at_height(
                    lon_sta, lat_sta, h_sta,
                    lon_sat, lat_sat, h_sat,
                    h_target_m=h_target
                )
            val = float(cref_slice.interp(lat=lat_p, lon=lon_p, method="linear").values)
            

            path_data.append({
                'height': h_actual,
                'lon': lon_p,
                'lat': lat_p,
                'ref': val if (not np.isnan(val) and val > 0) else 0.0
            })

        except:
            path_data.append({'height': h_target, 'lon': np.nan, 
                            'lat': np.nan, 'ref': 0.0})
    
    ref_values = np.array([d['ref'] for d in path_data])
    heights_actual = np.array([d['height'] for d in path_data])
    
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
        elevation_rad = np.deg2rad(el_deg)
    else:

        Pg = lonlat_to_ecef(lon_sta, lat_sta, h_sta)
        Ps = lonlat_to_ecef(lon_sat, lat_sat, h_sat)

        link_vec = Ps - Pg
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

    # print("path_max, weighted_ref, coverage:", path_max, weighted_ref, coverage)  # 调试用，正常跑可关闭
    LWI = (a * path_max + b * weighted_ref) * (1 + c * coverage)
    
    return LWI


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
    except:
        return (Now, np.nan)

# =======================================
# 并行外层函数
# =======================================
def compute_station_cref_parallel(use_ae, lon_sta, lat_sta, hgt_sta, coord_sat_list,
                                  h_target_m, start_time, nc_root, max_workers,
                                  save_path, nsteps, sta_name, params=None):
    """
    并行计算链路天气指标。sta_name 用于构造 NC 文件名。
    """
    if params is None:
        params = {
            'tropo_top_m': 12000.0,
            'melting_layer_m': 5000.0,
            'n_samples': 50
        }

    # ---- 打开NC文件 ----
    start_str = start_time.strftime("%Y%m%d%H%M%S")
    nc_file = os.path.join(nc_root, f"CREF_PRE_{start_str}_{sta_name}.nc")
    if not os.path.exists(nc_file):
        raise FileNotFoundError(f"{nc_file} not found")

    ds = xr.open_dataset(nc_file)
    cref_da = ds["CREF"]   # shape: (time, lat, lon)

    # ---- 构建任务列表 ----
    tasks = []
    Now = start_time
    for i in range(nsteps):
        tasks.append((
            use_ae,
            cref_da,          
            Now,
            lon_sta, lat_sta, hgt_sta,
            coord_sat_list[i],
            h_target_m, 
            params
        ))
        Now += timedelta(minutes=6)

    # ---- 并行计算 ----
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as exe:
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
    parser.add_argument("--json_dir", type=str, default="", help="json files directory (optional when using --ref_file)")
    parser.add_argument("--save_dir", type=str, required=True, help="directory to save output csv")
    parser.add_argument("--start_str", type=str, required=True, help="start time YYYYmmddHHMMSS")
    parser.add_argument("--cpu", type=int, required=True, help="number of CPUs to use")
    parser.add_argument("--n_pos", type=int, default=20, help="number of satellite positions")
    parser.add_argument("--target_h", type=float, default=8000, help="target height in meters")
    parser.add_argument("--sta_name", type=str, required=True, help="Station name")
    parser.add_argument("--ant_name", type=str, default="", help="Antenna name")
    parser.add_argument("--sat_name", type=str, default="", help="Satellite name")
    parser.add_argument("--use_json", action="store_true", help="use json files")
    parser.add_argument("--use_ae", action="store_true", help="use azimuth/elevation")
    parser.add_argument("--ref_file", type=str, default="", help="程引文件路径(时间,方位角,仰角)")
    parser.add_argument("--center_lat", type=float, default=None, help="站点纬度，ref_file 模式下必填（由地面站 JSON 提供）")
    parser.add_argument("--center_lon", type=float, default=None, help="站点经度")
    parser.add_argument("--center_alt", type=float, default=None, help="站点海拔(m)")
    parser.add_argument("--sat_lon", type=float, default=None, help="卫星经度（无程引模式）")
    parser.add_argument("--sat_lat", type=float, default=None, help="卫星纬度（无程引模式）")
    parser.add_argument("--sat_alt", type=float, default=35786000.0, help="卫星高度(m)（无程引模式）")

    args = parser.parse_args()
    t0 = time.perf_counter()   # 开始计时

    day_str = args.start_str[:8]
    dt = datetime.strptime(args.start_str, "%Y%m%d%H%M%S")
    json_time = dt.strftime("%Y%m%dT%H%M%SZ")
    json_file_name = f'L_{args.sta_name}_{args.ant_name}_{args.sat_name}_{json_time}_*.geojson'
    json_file_dir = f'{args.json_dir}/{day_str}' if args.json_dir else ""
    json_file_path = f'{json_file_dir}/{json_file_name}' if json_file_dir else ""

    if args.use_json and args.json_dir and os.path.exists(json_file_path):
        with open(json_file_path, 'r', encoding='utf-8') as f:
            geo_data = json.load(f)

        test_mode = False
        if test_mode:
            lon_sta = float(geo_data['lon'])
            lat_sta = float(geo_data['lat'])
            h_sta = float(geo_data.get('alt', 0))
            coord_sat_list = geo_data['azi_ele']
            coord_sat_list = coord_sat_list[:20]
        else:
            # ============ Station info ============ #
            sta_name = geo_data['stationId'] # 站点名称 e.g. TC
            lat_sta = geo_data['lat'] # 站点纬度
            lon_sta = geo_data['lon'] # 站点经度
            h_sta = geo_data['alt'] # 站点高度
            ant_id = geo_data['antennaId'] # 地面站天线名称 e.g. TX1

            # ============ Satellite info  ============ #
            sat_name = geo_data['satelliteId']
            features = geo_data['features']
            time_list = []
            coord_sat_list = []
            for feature in features:
                properties = feature['properties'] # 获取要素的属性信息
                geometry = feature['geometry'] # 获取要素的几何数据
                time = properties['t'] 
                coordinates = geometry['coordinates'] # 获取要素的坐标
                time_list.append(time)
                coord_sat_list.append(coordinates)

        # start_str_pre = datetime.strptime(time_list[0], "%Y%m%d%H%M%SS") # %Y%m%d%H%M%S
        # end_str_pre = datetime.strptime(time_list[-1], "%Y%m%d%H%M%S")
    
        start = datetime.strptime(args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1)
        start_str_pre = start.strftime("%Y%m%d%H%M%S") 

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
            nsteps=args.n_pos,
            sta_name=args.sta_name,
        )

        df['Time'] = df['Time'].astype(str)
        features = geo_data['features']

        for i, feature in enumerate(features):
            feature['properties']['PRETime'] = df.loc[i, 'Time']
            feature['properties']['CREF'] = float(df.loc[i, 'CREF'])

    elif getattr(args, 'ref_file', None) and os.path.isfile(getattr(args, 'ref_file', '')):
        # 链路雨衰工具模式：程引文件；站点经纬高由调用方传入（JSON），不依赖 stations_config
        if (getattr(args, 'center_lat', None) is None or
                getattr(args, 'center_lon', None) is None or
                getattr(args, 'center_alt', None) is None):
            raise ValueError("ref_file 模式下必须传入 --center_lat --center_lon --center_alt（由地面站 JSON 提供）")
        lat_sta = float(args.center_lat)
        lon_sta = float(args.center_lon)
        h_sta = float(args.center_alt)

        # 解析程引文件：时间,方位角,仰角
        azel_list = []
        with open(args.ref_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) < 3:
                    parts = line.split()
                if len(parts) >= 3:
                    try:
                        azel_list.append((float(parts[1]), float(parts[2])))
                    except (ValueError, IndexError):
                        pass
        n_need = getattr(args, 'n_pos', 20)
        while len(azel_list) < n_need:
            azel_list.append(azel_list[-1] if azel_list else (0.0, 0.0))
        coord_sat_list = azel_list[:n_need]

        start = datetime.strptime(args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1)
        start_str_pre = start.strftime("%Y%m%d%H%M%S")
        save_path = os.path.join(args.save_dir, f"CREF_PRE_{start_str_pre}_{args.sta_name}.csv")

        df = compute_station_cref_parallel(
            use_ae=True,
            lon_sta=lon_sta,
            lat_sta=lat_sta,
            hgt_sta=h_sta,
            coord_sat_list=coord_sat_list,
            h_target_m=args.target_h,
            start_time=start,
            nc_root=args.nc_root,
            max_workers=args.cpu,
            save_path=save_path,
            nsteps=n_need,
            sta_name=args.sta_name,
        )
        # 程引的方位角、仰角写入 CSV，供 step3_2 频段缩放使用
        n_c = len(coord_sat_list)
        idx = [min(i, n_c - 1) for i in range(len(df))]
        df['Azimuth'] = [coord_sat_list[j][0] for j in idx]
        df['Elevation'] = [coord_sat_list[j][1] for j in idx]
        df.to_csv(save_path, index=False)

    else:
        if (args.center_lat is None or args.center_lon is None or args.center_alt is None):
            raise ValueError(
                "非 use_json / ref_file 路径时须传入 --center_lat --center_lon --center_alt；"
                "站点信息由外部 JSON 提供，不再使用 stations_config。"
            )
        lat_sta = float(args.center_lat)
        lon_sta = float(args.center_lon)
        h_sta = float(args.center_alt)
        n_need = int(args.n_pos)

        # 无程引模式：由调用方显式传入卫星经纬高
        if args.sat_lon is not None and args.sat_lat is not None:
            sat_lon = float(args.sat_lon)
            sat_lat = float(args.sat_lat)
            sat_alt = float(args.sat_alt if args.sat_alt is not None else 35786000.0)
            coord_sat_list = [[sat_lon, sat_lat, sat_alt] for _ in range(n_need)]
        else:
            if args.sta_name in ('Tongchuan', 'Xiongan', 'Jiamusi'):
                lon_sat_list = [152.8]  * n_need
                lat_sat_list = [0] * n_need
                hgt_sat = 35786000.0
            elif args.sta_name in ('Kashi', 'Lasa'):
                lon_sat_list = [33.5]  * n_need
                lat_sat_list = [0] * n_need
                hgt_sat = 35786000.0
            else: # 其他站点需要进一步对应修改
                lon_sat_list = [33.5]  * n_need
                lat_sat_list = [0] * n_need
                hgt_sat = 35786000.0

            coord_sat_list = [[lon, lat, hgt_sat] for lon, lat in zip(lon_sat_list, lat_sat_list)]

        start = datetime.strptime(args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1)
        start_str_pre = start.strftime("%Y%m%d%H%M%S") 
        
        save_path = os.path.join(args.save_dir, f"CREF_PRE_{start_str_pre}_{args.sta_name}.csv")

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
            nsteps=n_need,
            sta_name=args.sta_name,
        )

    t1 = time.perf_counter()   # 结束计时

    print(f"提取星地链路的雷达反射率预测值总耗时: {t1 - t0:.2f} 秒")

