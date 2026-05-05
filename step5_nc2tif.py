#!/usr/bin/env python3
import rasterio
from rasterio.transform import from_bounds
from rasterio.enums import Resampling
import numpy as np
from netCDF4 import Dataset
from glob import iglob
from os.path import join
from datetime import datetime, timedelta
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from os import makedirs
import os
import argparse

try:
    from scipy.ndimage import zoom as _zoom2d
except ImportError:
    _zoom2d = None
"""
前置条件：
1. 输入文件NC约束条件:
    a. 全部数据均位于经纬度范围内： 73, 54.2, 135, 12.2
    b. 数据集 CREF 为 (time, lat, lon)；站点块可为 128×128 或 256×256 等，但地理范围需与全国 0.02° 网格一致
    c. 全国 TIF 网格分辨率 0.02°（与 lon/lat 索引起算方式一致）
    d. 经纬度数据集排列顺序均为由小到大
2. tif文件数据 (count, 纬度, 经度)

功能：
将同一时刻不同站点的NetCDF预报文件拼接成全国范围的GeoTIFF文件
"""
@dataclass
class nc2tif:
    forecast_time: str  # 预报开始时间 %Y%m%d%H%M%S
    input_path: str    # 输入目录（包含日期子目录）
    output_path: str   # TIF 根目录（如 .../tiff），其下按各文件预报日分子目录 YYYYMMDD/
    date_str: str      # 日期字符串 %Y%m%d，用于输入子目录（NC 所在日，即 run 的 start_date 日期）
    max_workers: int = None  # 线程数，None表示使用CPU核心数
    output_date_str: str = None  # 兼容保留；TIF 已按文件名预报时刻分 YYYYMMDD/ 子目录，此字段不再参与路径

    def __post_init__(self):
        # tif数据输出总列数(经度)
        self.width = 3100
        # tif数据输出总行数(纬度)
        self.height = 2100
        # 经纬度范围
        self.west, self.south, self.east, self.north = 73, 12.2, 135, 54.2
        # 输入：NC 在 results/date_str（run 的 start 日期）
        # 输出：TIF 根目录为 output_path（如 .../tiff），每个文件按文件名中预报时刻的日历日写入 tiff/YYYYMMDD/CREF_PRE_....tif
        self.input_dir = join(self.input_path, self.date_str)
        self.tif_root = self.output_path
        makedirs(self.tif_root, exist_ok=True)
        self.cell_deg = 0.02

    @staticmethod
    def _national_extent_pixels(lat: np.ndarray, lon: np.ndarray, cell_deg: float) -> tuple[int, int]:
        """按经纬度跨度换算在全国 0.02° 网格上应占的像元数（与原先 256×256≈5.1° 块一致）。"""
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        span_lat = abs(float(lat[0] - lat[-1]))
        span_lon = abs(float(lon[-1] - lon[0]))
        nh = max(1, int(round(span_lat / cell_deg)) + 1)
        nw = max(1, int(round(span_lon / cell_deg)) + 1)
        return nh, nw

    def _resize_block_to_shape(self, block: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        """将站点块双线性缩放到全国网格上的目标尺寸；无 scipy 时用最近邻索引。"""
        h, w = block.shape
        if h == out_h and w == out_w:
            return block
        if _zoom2d is not None:
            z = _zoom2d(block.astype(np.float32), (out_h / h, out_w / w), order=1)
            return np.round(z).astype(np.int16)
        yi = np.clip(np.round(np.linspace(0, h - 1, out_h)).astype(int), 0, h - 1)
        xi = np.clip(np.round(np.linspace(0, w - 1, out_w)).astype(int), 0, w - 1)
        return block[np.ix_(yi, xi)]

    def _read_one_nc(self, f_nc: str):
        """读单个 NC，成功返回 (f_nc, i_lat, i_lon, data, lat, lon)，失败返回六元组含 None。"""
        try:
            with Dataset(f_nc, 'r') as f:
                if 'CREF' not in f.variables:
                    print(f"⚠️  {os.path.basename(f_nc)}: Missing 'CREF' variable, skipping")
                    return (f_nc, None, None, None, None, None)
                cref_shape = f['CREF'].shape
                if len(cref_shape) != 3:
                    print(f"⚠️  {os.path.basename(f_nc)}: Invalid CREF shape {cref_shape}, expected 3D, skipping")
                    return (f_nc, None, None, None, None, None)
                lat = np.asarray(f['lat'][:], dtype=np.float64)
                lon = np.asarray(f['lon'][:], dtype=np.float64)
                i_lat = int((self.north - lat[0] + 0.01) / self.cell_deg)
                i_lon = int((lon[0] - self.west) / self.cell_deg)
                temp_data = f['CREF'][:20].transpose(0, 2, 1)
                temp_data[temp_data < 0] = 0
                temp_data = np.round(temp_data).astype(np.int16)
                print(f"  ✓ Loaded: {os.path.basename(f_nc)} (shape: {cref_shape})")
                return (f_nc, i_lat, i_lon, temp_data, lat, lon)
        except Exception as e:
            print(f"❌ Error reading {os.path.basename(f_nc)}: {e}")
            return (f_nc, None, None, None, None, None)

    def read_nc(self) -> tuple[list[int], list[int], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        pattern = join(self.input_dir, f'CREF_PRE_{self.forecast_time}_*.nc')
        print(f"Looking for NC files matching: {pattern}")
        files = sorted(iglob(pattern))
        if not files:
            print(f"⚠️  Warning: No matching NC files found for forecast time {self.forecast_time}")
            return [], [], [], [], []
        # 顺序读入 NC（netCDF-C 库多线程并发 open 会触发断言崩溃，故不用并行读）
        index_lat, index_lon, data_nc = [], [], []
        lat_list, lon_list = [], []
        for f_nc in files:
            _fn, i_lat, i_lon, data, lat, lon = self._read_one_nc(f_nc)
            if i_lat is not None and i_lon is not None and data is not None and lat is not None and lon is not None:
                index_lat.append(i_lat)
                index_lon.append(i_lon)
                data_nc.append(data)
                lat_list.append(lat)
                lon_list.append(lon)
        print(f"Total station NC files loaded: {len(data_nc)} (stitching {'all ' + str(len(data_nc)) if data_nc else 'none'} into national TIF)")
        return index_lat, index_lon, data_nc, lat_list, lon_list
    
    def _write_single_tif(
        self,
        i: int,
        index_lat: list,
        index_lon: list,
        data_nc: list,
        lat_list: list,
        lon_list: list,
    ):
        """
        写入单个时间步的 TIFF 文件（用于多线程）
        
        参数:
        i: 时间步索引
        index_lat: 纬度索引列表
        index_lon: 经度索引列表
        data_nc: NetCDF 数据列表
        lat_list / lon_list: 各站 lat/lon 向量，用于把 128×128 等重采样到与 0.02° 全国网格一致的像元数
        """
        try:
            # 创建数据数组
            data = np.zeros((self.height, self.width), dtype=np.int16)
            for i_lat, i_lon, d_nc, lat, lon in zip(index_lat, index_lon, data_nc, lat_list, lon_list):
                # d_nc 为 (time, lon, lat)，全国 TIF 为 (row=纬度高→低, col=经度)
                block = d_nc[i, :, :].T  # (lat, lon)->(row, col)，lat[0]=北
                dest_h, dest_w = self._national_extent_pixels(lat, lon, self.cell_deg)
                block = self._resize_block_to_shape(block, dest_h, dest_w)
                # 只写入与全国网格重叠部分（块在地理上对应 dest_h×dest_w 个 0.02° 像元）
                row_start = max(0, i_lat)
                col_start = max(0, i_lon)
                row_end = min(i_lat + dest_h, self.height)
                col_end = min(i_lon + dest_w, self.width)
                n_rows = row_end - row_start
                n_cols = col_end - col_start
                if n_rows <= 0 or n_cols <= 0:
                    continue
                src_row = max(0, -i_lat)
                src_col = max(0, -i_lon)
                data[row_start:row_end, col_start:col_end] = block[
                    src_row : src_row + n_rows, src_col : src_col + n_cols
                ]
            
            # 按该时间步预报时刻的日历日分子目录：如 202604192354 -> tiff/20260419/，202604200000 -> tiff/20260420/
            ts = datetime.strptime(self.forecast_time, "%Y%m%d%H%M%S") + timedelta(minutes=i * 6)
            tif_date = ts.strftime("%Y%m%d")
            out_dir = join(self.tif_root, tif_date)
            makedirs(out_dir, exist_ok=True)
            output_filename = join(out_dir, f"CREF_PRE_{ts.strftime('%Y%m%d%H%M%S')}.tif")
            
            # 写入 TIFF 文件
            with rasterio.open(
                output_filename,
                'w',
                driver='GTiff',
                height=self.height,
                width=self.width,
                count=1,
                dtype=np.int16,
                crs='EPSG:4326',  # WGS84坐标系
                transform=from_bounds(self.west, self.south, self.east, self.north, self.width, self.height),
                compress='lzw',
                tiled=True,
                blockxsize=256,
                blockysize=256,
                interleave='band',
                photometric='minisblack',
                predictor=2,
            ) as dst:
                dst.write(data, 1)
                dst.build_overviews([2, 4], Resampling.average)
                dst.update_tags(OVERVIEW_RESAMPLING='AVERAGE',
                        GDAL_TIFF_OVR_BLOCKSIZE='256')
            
            return i, output_filename, None
        except Exception as e:
            return i, None, str(e)
    
    def write_tif(self, *args):
        """
        多线程版本：并行写入多个时间步的 TIFF 文件。
        将同一时刻、多站点的 NC 块按经纬度重采样到 0.02° 网格后拼成全国 2100×3100 的 TIF。
        """
        index_lat, index_lon, data_nc, lat_list, lon_list = args
        
        # 检查是否有数据
        if not data_nc or len(data_nc) == 0:
            print(f"❌ 没有找到任何NC文件，无法生成TIFF")
            return
        
        num_stations = len(data_nc)
        print(f"Stitching {num_stations} station block(s) into national GeoTIFF (2100×3100).")
        
        try:
            num_timesteps = data_nc[0].shape[0]
        except Exception as e:
            print(f"❌ 读取数据失败: {e}")
            return
        
        # 确定线程数
        if self.max_workers is None:
            max_workers = min(os.cpu_count() or 4, num_timesteps)
        else:
            max_workers = min(self.max_workers, num_timesteps)
        print(f'max_workers: {max_workers}')
        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            futures = {
                executor.submit(
                    self._write_single_tif,
                    i,
                    index_lat,
                    index_lon,
                    data_nc,
                    lat_list,
                    lon_list,
                ): i
                for i in range(num_timesteps)
            }
            
            # 收集结果并处理异常
            completed = 0
            errors = []
            for future in as_completed(futures):
                i, filename, error = future.result()
                completed += 1
                
                if error:
                    errors.append((i, filename, error))
                    print(f"❌ 时间步 {i} 写入失败: {error}")
                else:
                    print(f"✅ [{completed}/{num_timesteps}] 时间步 {i} 写入成功: {os.path.basename(filename)}")
        
        # 输出总结
        print(f"\n写入完成: 成功 {completed - len(errors)}/{num_timesteps}, 失败 {len(errors)}/{num_timesteps}")
        if errors:
            print("\n失败的文件:")
            for i, filename, error in errors:
                print(f"  时间步 {i}: {error}")

    def __call__(self):
        self.write_tif(*self.read_nc())



    def test(self, lon_index: int = 10, lat_index: int = 10):
        with Dataset('../temp/CREF_PRE_20250530040000_Kashi(1).nc') as f:
            lon_source1 = f['lon'][lon_index]
            lat_source1 = f['lat'][lat_index]
            lon1 = int((f['lon'][lon_index] - self.west) / 0.02)
            lat1 = int((self.north - f['lat'][lat_index] + 0.01) / 0.02)
            cref1 = np.round(f['CREF'][5][lon_index, lat_index]).astype(np.int16)

        with Dataset('../temp/CREF_PRE_20250530040000_Xiongan(1).nc') as f:
            lon_source2 = f['lon'][lon_index]
            lat_source2 = f['lat'][lat_index]
            lon2 = int((f['lon'][lon_index] - self.west) / 0.02)
            lat2 = int((self.north - f['lat'][lat_index] + 0.01) / 0.02)
            cref2 = np.round(f['CREF'][5][lon_index, lat_index]).astype(np.int16)

        with rasterio.open('output/CREF_PRE_20250530043000.tif', 'r') as src:
            print(f' \tlon\tlat\tcref',
                  f'nc1\t{lon_source1:.3f}\t{lat_source1:.3f}\t{cref1}',
                  f'tif\t{src.transform*(lon1, lat1)}\t{src.read()[0][lat1, lon1]}',
                  f'nc2\t{lon_source2:.3f}\t{lat_source2:.3f}\t{cref2}',
                  f'tif\t{src.transform*(lon2, lat2)}\t{src.read()[0][lat2, lon2]}',
                  sep='\n', end='\n\n')

def main():
    parser = argparse.ArgumentParser(description='将同一时刻不同站点的NetCDF预报文件拼接成全国范围的GeoTIFF文件')
    parser.add_argument('--forecast_time', type=str, required=True,
                        help='预报开始时间，格式：%Y%m%d%H%M%S (例如: 20250530080600)')
    parser.add_argument('--date_str', type=str, required=True,
                        help='输入目录日期子目录 YYYYMMDD，与 start_date 同日（NC 在 results/date_str 下）')
    parser.add_argument('--output_date', type=str, default=None,
                        help='已忽略：TIF 按每个输出文件名中的预报时刻写入 tiff/YYYYMMDD/')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='输入目录（包含日期子目录，例如: /home/delta/lizhong/atten_1/results)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='TIF 根目录（如 .../tiff），其下自动建 YYYYMMDD/ 子目录')
    parser.add_argument('--max_workers', type=int, default=None,
                        help='线程数，None表示自动使用CPU核心数')
    
    args = parser.parse_args()
    
    # 验证时间格式
    try:
        datetime.strptime(args.forecast_time, '%Y%m%d%H%M%S')
    except ValueError:
        print(f"❌ 错误: forecast_time 格式不正确: {args.forecast_time}")
        print("   正确格式: %Y%m%d%H%M%S (例如: 20250530080600)")
        return 1
    
    try:
        datetime.strptime(args.date_str, '%Y%m%d')
    except ValueError:
        print(f"❌ 错误: date_str 格式不正确: {args.date_str}")
        print("   正确格式: %Y%m%d (例如: 20250530)")
        return 1
    if args.output_date is not None:
        try:
            datetime.strptime(args.output_date, '%Y%m%d')
        except ValueError:
            print(f"❌ 错误: output_date 格式不正确: {args.output_date}")
            return 1
    
    print("=" * 60)
    print("Step 5: NetCDF to GeoTIFF Conversion")
    print("=" * 60)
    print(f"Forecast time: {args.forecast_time}")
    print(f"Input date (NC subdir): {args.date_str}")
    print(f"Output date (TIF subdir): 按各 TIF 文件名预报时刻自动分 YYYYMMDD/（--output_date 已忽略）")
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Max workers: {args.max_workers or 'auto'}")
    print("=" * 60)
    
    n = nc2tif(
        forecast_time=args.forecast_time,
        input_path=args.input_dir,
        output_path=args.output_dir,
        date_str=args.date_str,
        max_workers=args.max_workers,
        output_date_str=args.output_date,
    )
    n()
    
    return 0

if __name__ == '__main__':
    exit(main())
