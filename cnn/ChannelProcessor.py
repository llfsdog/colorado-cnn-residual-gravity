import math
import numpy as np

class ChannelProcessor:
    def __init__(self, slice_wide):
        self.slice_wide = slice_wide
        self.wide_num_l = math.ceil(self.slice_wide / 2 - 1)
        self.wide_num_r = math.floor(self.slice_wide / 2 + 1)

    def make_slice(self, points, res, data, data_lon_start, data_lat_start, dtype=np.float64):
        """
        Load and process data with given resolution
        
        Args:
            points: Input points array with shape (N, 2) containing lon/lat coordinates
            res: Resolution in seconds
            data: Input data array
            data_lon_start: Starting longitude of the data grid
            data_lat_start: Starting latitude of the data grid
            dtype: Output array dtype (default float64 preserves original pipeline)
        """
        channel = np.zeros((len(points), self.slice_wide, self.slice_wide, 1), dtype=dtype)
        
        for i in range(len(points)):
            # 计算目标点周围的地理范围（度）
            half_window = (self.slice_wide * res) / (2 * 3600)  # 转换为度
            target_lon = points[i, 0]
            target_lat = points[i, 1]
            
            # 计算在data中的索引位置
            lon_num_min = math.floor((target_lon - half_window - data_lon_start) * 3600 / res)
            lon_num_max = math.floor((target_lon + half_window - data_lon_start) * 3600 / res)
            lat_num_min = math.floor((target_lat - half_window - data_lat_start) * 3600 / res)
            lat_num_max = math.floor((target_lat + half_window - data_lat_start) * 3600 / res)
            
            # 确保切片大小正确
            if lon_num_max - lon_num_min != self.slice_wide:
                lon_num_max = lon_num_min + self.slice_wide
            if lat_num_max - lat_num_min != self.slice_wide:
                lat_num_max = lat_num_min + self.slice_wide
                
            # 边界检查
            if (lon_num_min < 0 or lon_num_max > data.shape[1] or 
                lat_num_min < 0 or lat_num_max > data.shape[0]):
                raise ValueError(f"Point {target_lon}, {target_lat} 的切片范围超出数据范围")
                
            channel[i, 0:self.slice_wide, 0:self.slice_wide, 0] = data[lat_num_min:lat_num_max,
                                                                       lon_num_min:lon_num_max]
            
        return channel

    def process_multiple_channels(self, points, data_configs, dtype=np.float64, preallocate=False):
        """
        Process multiple channels in one go
        
        Args:
            points: Input points array
            data_configs: List of tuples, each containing (resolution, data_array, lon_start, lat_start)
            dtype: Output array dtype
            preallocate: Avoid retaining all individual channels before concatenation
        """
        if preallocate or dtype != np.float64:
            out = np.empty((len(points), self.slice_wide, self.slice_wide, len(data_configs)), dtype=dtype)
            for idx, (res, data, lon_start, lat_start) in enumerate(data_configs):
                out[:, :, :, idx:idx + 1] = self.make_slice(points, res, data, lon_start, lat_start, dtype=dtype)
            return out

        channel_data_list = []
        
        for config in data_configs:
            res, data, lon_start, lat_start = config
            slice_data = self.make_slice(points, res, data, lon_start, lat_start)
            channel_data_list.append(slice_data)
            
        return ChannelProcessor.combine_slices(channel_data_list)

    @staticmethod
    def combine_slices(channel_data_list):
        """
        Combine channels from different resolutions.  Handles a variable number of channels.

        Args:
            channel_data_list: A list of NumPy arrays, where each array represents a channel's data.  All arrays must have the same shape except for the last axis (number of channels).

        Returns:
            Combined channel data as a single NumPy array.  Returns None if the input list is empty or contains arrays with inconsistent shapes.
        """
        if not channel_data_list:
            print("Error: The input list is empty.")
            return None

        shape = channel_data_list[0].shape[:-1]
        for data in channel_data_list:
            if data.shape[:-1] != shape:
                print("Error: Input arrays have inconsistent shapes.")
                return None

        return np.concatenate(channel_data_list, axis=-1)
