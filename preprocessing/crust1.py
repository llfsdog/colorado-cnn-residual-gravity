import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import xarray as xr

def process_xyz_files(folder_path):
    """
    处理xyz文件为全球1度网格数据
    
    Parameters:
        folder_path (str): xyz文件所在文件夹路径
    """
    xyz_files = list(Path(folder_path).glob('*.xyz'))
    
    for xyz_file in xyz_files:
        # 读取xyz数据
        data = pd.read_csv(xyz_file, delimiter='\s+', header=None, 
                          names=['lon', 'lat', 'value'])
        
        # 确定数据范围
        lon_min, lon_max = data['lon'].min(), data['lon'].max()
        lat_min, lat_max = data['lat'].min(), data['lat'].max()
        
        # 设置格网分辨率
        resolution = 1  # 1度 x 1度
        
        # 创建格网
        longitudes = np.arange(lon_min, lon_max + resolution, resolution)
        latitudes = np.arange(lat_min, lat_max + resolution, resolution)
        
        # 创建格网数据
        grid = np.zeros((len(latitudes), len(longitudes)))
        
        # 填充格网数据
        for _, row in data.iterrows():
            lon_idx = int((row['lon'] - lon_min) / resolution)
            lat_idx = int((row['lat'] - lat_min) / resolution)
            grid[lat_idx, lon_idx] = row['value']
        
        # 创建DataArray
                # 创建DataArray，添加 name 参数
        da = xr.DataArray(
            data=grid,
            dims=['latitude', 'longitude'],  # 更改维度名称为更有意义的名称
            coords={
                'latitude': latitudes,
                'longitude': longitudes
            },
            name=xyz_file.stem  # 添加这一行，使用文件名作为变量名
        )
        
        # 将 DataArray 转换为 Dataset 并保存
        ds = da.to_dataset()
        output_nc = xyz_file.with_suffix('.nc')
        ds.to_netcdf(output_nc)
        
        # 绘图
        plt.figure(figsize=(12, 6))
        plt.imshow(grid, extent=[lon_min, lon_max, lat_min, lat_max],
                  cmap='viridis', aspect='auto', origin='lower')
        plt.colorbar(label='Value')
        plt.title(xyz_file.stem)
        plt.xlabel('Longitude')
        plt.ylabel('Latitude')
        plt.savefig(xyz_file.with_suffix('.png'))
        plt.close()
        
        print(f"Processed {xyz_file.name}")

def process_colorado_region(nc_folder, resolution_sec, output_dir):
    """
    处理nc文件，插值并裁剪科罗拉多地区
    
    Parameters:
        nc_folder (str): nc文件所在文件夹路径
        resolution_sec (float): 输出分辨率，单位为弧秒，默认3弧秒
    """
    nc_files = [Path(nc_folder) / f'{n}.nc' for n in ('crsthk', 'sedthk', 'depthtomoho')]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for nc_file in nc_files:
        # 读取nc文件
        ds = xr.open_dataset(nc_file)
        data = ds[list(ds.data_vars)[0]]
        
        # 创建新网格
        resolution_deg = resolution_sec/3600  # 转换为度
        new_lon = np.arange(-112, -100, resolution_deg)
        new_lat = np.arange(33, 42, resolution_deg)
        
        # 对数据进行插值
        interpolated = data.interp(
            longitude=new_lon,
            latitude=new_lat,
            method='linear'
        )
        
        # 保存科罗拉多地区数据
        output_name = str(Path(output_dir) / f"Colorado{resolution_sec:g}s_{nc_file.stem}.nc")
        interpolated.to_netcdf(output_name)
        
        # 绘制科罗拉多地区图
        plt.figure(figsize=(10, 6))
        im = plt.imshow(interpolated, 
                  extent=[-112, -100, 33, 42],
                  cmap='viridis', 
                  aspect='auto',
                  origin='lower')
        plt.colorbar(im, label='km')
        plt.title(f"{nc_file.stem}")
        plt.xlabel('Longitude[°]')
        plt.ylabel('Latitude[°]')
        plt.savefig(Path(output_dir) / f"Colorado{resolution_sec:g}s_{nc_file.stem}.png")
        plt.close()
        
        print(f"Processed Colorado region for {nc_file.name}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Original linear CRUST1.0 interpolation; 3 arcseconds for the paper.")
    ap.add_argument("--input", required=True, help="Directory with crsthk/sedthk/depthtomoho.nc")
    ap.add_argument("--output", required=True)
    ap.add_argument("--resolution", type=float, default=3)
    ap.add_argument("--from-xyz", action="store_true", help="First convert provider XYZ files in --input to netCDF")
    args = ap.parse_args()
    if args.from_xyz:
        process_xyz_files(args.input)
    process_colorado_region(args.input, args.resolution, args.output)
