import os
import time
import pickle
import numpy as np
from tqdm import tqdm
from torch.utils import data
from .loaders import list_pkl_filenames_from_prepared
from rodnet.core.confidence_map.ops import add_noise_channel_3d

class DualRadarDataset(data.Dataset):
    """
    Pytorch Dataloader for Dual 4D Radar (RAD + RED) Dataset
    """
    def __init__(self, data_dir, dataset, config_dict, split, noise_channel=False, subset=None):
        self.data_dir = data_dir
        self.dataset = dataset
        self.config_dict = config_dict
        self.n_class = dataset.object_cfg.n_class
        self.split = split
        self.noise_channel = noise_channel
        
        # 因为我们是单阶段端到端检测直接回归 3D 空间，
        # 通常不需要像原来那样传入一段时序序列 (win_size)，这里简化为单帧处理。
        self.stride = config_dict['train_cfg'].get('train_stride', 1)

        self.image_paths = []
        # 将原来的 radar_paths 替换为双雷达路径
        # self.rad_paths = []  # 水平雷达 RAD 立方体路径
        # self.red_paths = []  # 垂直雷达 RED 立方体路径
        self.radar_paths=[]
        self.obj_infos = []
        self.confmaps = []   # 这里的 confmap 将是 3D 的置信立方体
        self.n_data = 0
        self.index_mapping = []

        if subset is not None:
            self.data_files = [subset + '.pkl']
        else:
            self.data_files = list_pkl_filenames_from_prepared(data_dir, split)
        self.seq_names = [name.split('.')[0] for name in self.data_files]

        print(f"Loading {split} dataset...")
        for seq_id, data_file in enumerate(tqdm(self.data_files)):
            data_file_path = os.path.join(data_dir, split, data_file)
            data_details = pickle.load(open(data_file_path, 'rb'))
            
            n_frame = data_details['n_frame']
            self.image_paths.append(data_details.get('image_paths', [None]*n_frame))
            
            # # 假设你以后生成的 pkl 文件里会保存 rad_paths 和 red_paths
            # self.rad_paths.append(data_details['rad_paths'])
            # self.red_paths.append(data_details['red_paths'])
            # ✅ 改成下面这行，读取原版的单雷达路径
            self.radar_paths.append(data_details['radar_paths'])
            
            # 计算数据量和建立索引映射
            for data_id in range(0, n_frame, self.stride):
                self.index_mapping.append([seq_id, data_id])
                self.n_data += 1
                
            if data_details['anno'] is not None:
                self.obj_infos.append(data_details['anno']['metadata'])
                self.confmaps.append(data_details['anno']['confmaps'])

    def __len__(self):
        return self.n_data
    
    def __getitem__(self, index):
        seq_id, data_id = self.index_mapping[index]
        seq_name = self.seq_names[seq_id]
        
        # 对于标准 CRUW 数据集，我们只读取雷达路径列表
        # (假设你处理好的 CRUW 数据路径存在 radar_paths 中)
        rad_path = self.radar_paths[seq_id][data_id]  
        # 👇【新增补丁】：如果 rad_path 是个列表，我们就强行取出它的第一个元素（字符串）
        if isinstance(rad_path, list):
            rad_path = rad_path[0]
        data_dict = dict(
            status=True,
            seq_names=seq_name,
            image_paths=[self.image_paths[seq_id][data_id]],
            start_frame=data_id,
            end_frame=data_id
        )

        E_size = 16  # 我们假想的俯仰角大小

        try:
            # 1. 正常读取 CRUW 的真实 2D 雷达 (Range, Azimuth, Doppler)
            rad_npy = np.load(rad_path) 
            
            # 2. 🛑 魔法伪装：用全 1 矩阵伪造一个垂直雷达 RED (Range, Elevation, Doppler)
            # 这样融合相乘的时候，原本的 RAD 特征不会被改变
            red_npy = np.ones((rad_npy.shape[0], E_size, rad_npy.shape[2]), dtype=np.float32)
            
            # 3. 按照之前的逻辑扩展并相乘
            rad_expanded = np.expand_dims(rad_npy, axis=2) # (R, A, 1, D)
            red_expanded = np.expand_dims(red_npy, axis=1) # (R, 1, E, D)
            fusion_4d = rad_expanded * red_expanded        # 变成 (R, A, E, D)
            
            # 4. 转换维度顺序 (D, R, A, E)
            fusion_4d = np.transpose(fusion_4d, (3, 0, 1, 2))
            data_dict['radar_data'] = fusion_4d.astype(np.float32)

        except Exception as e:
            data_dict['status'] = False
            print(f"Error loading data: {e}")
            return data_dict

        # 5. 处理标签 (将 2D 标签强行拉伸成 3D)
        if len(self.confmaps) != 0:
            # 原始 CRUW 标签是 (n_class, Range, Azimuth)
            confmap_gt_2d = self.confmaps[seq_id][data_id] 

            # 👇 【新增核心补丁】：强制只取前 n_class 个通道，丢掉原本 pkl 里的冗余通道！
            confmap_gt_2d = confmap_gt_2d[:self.n_class]
            
            # 把它在最后增加一个维度并复制 16 份，变成 (n_class, Range, Azimuth, Elevation)
            confmap_gt_3d = np.expand_dims(confmap_gt_2d, axis=-1)
            confmap_gt_3d = np.repeat(confmap_gt_3d, E_size, axis=-1)
            
            if self.noise_channel:
                confmap_gt_3d = add_noise_channel_3d(confmap_gt_3d, self.dataset, self.config_dict)
            else:
                confmap_gt_3d = confmap_gt_3d[:self.n_class]
            
            data_dict['anno'] = dict(
                obj_infos=[self.obj_infos[seq_id][data_id]],
                confmaps=confmap_gt_3d.astype(np.float32),
            )
        else:
            data_dict['anno'] = None

        return data_dict

    # def __getitem__(self, index):
    #     seq_id, data_id = self.index_mapping[index]
    #     seq_name = self.seq_names[seq_id]
        
    #     rad_path = self.rad_paths[seq_id][data_id]
    #     red_path = self.red_paths[seq_id][data_id]
        
    #     data_dict = dict(
    #         status=True,
    #         seq_names=seq_name,
    #         image_paths=[self.image_paths[seq_id][data_id]],
    #         start_frame=data_id,
    #         end_frame=data_id
    #     )

    #     try:
    #         # 1. 加载双雷达原始 3D 立方体
    #         # 假设存下来的 npy 形状为: RAD (Range, Azimuth, Doppler)
    #         # 假设存下来的 npy 形状为: RED (Range, Elevation, Doppler)
    #         rad_npy = np.load(rad_path) 
    #         red_npy = np.load(red_path)
            
    #         # 2. 核心创新点：维度扩展 (Unsqueeze/Expand_dims)
    #         # 将 RAD 从 (R, A, D) -> (R, A, 1, D)
    #         rad_expanded = np.expand_dims(rad_npy, axis=2)
    #         # 将 RED 从 (R, E, D) -> (R, 1, E, D)
    #         red_expanded = np.expand_dims(red_npy, axis=1)
            
    #         # 3. 核心创新点：逐元素乘法融合 (Element-wise Multiplication)
    #         # 利用 Numpy 的广播机制 (Broadcasting)，自动补齐为 (R, A, E, D)
    #         fusion_4d = rad_expanded * red_expanded
            
    #         # 4. 转换维度顺序以适配 PyTorch 的 3D 卷积
    #         # PyTorch 3D 卷积的输入格式必须是 (Channel, Depth, Height, Width)
    #         # 你的任务书要求在 "范围-方位-俯仰 (R-A-E)" 子空间回归，
    #         # 因此，我们将多普勒 (Doppler) 作为通道维度 (Channel)！
    #         # 转换前: (Range, Azimuth, Elevation, Doppler) -> 索引 (0, 1, 2, 3)
    #         # 转换后: (Doppler, Range, Azimuth, Elevation) -> 索引 (3, 0, 1, 2)
    #         fusion_4d = np.transpose(fusion_4d, (3, 0, 1, 2))
            
    #         # 转换为 Float32 保证训练不报错
    #         data_dict['radar_data'] = fusion_4d.astype(np.float32)

    #     except Exception as e:
    #         data_dict['status'] = False
    #         print(f"Error loading data at {rad_path} or {red_path}: {e}")
    #         return data_dict

    #     # 5. 加载高斯衰减标签 (置信立方体)
    #     if len(self.confmaps) != 0:
    #         # 取出当前帧的 3D Label (假设读出来的是只包含目标类别的 conf_cube)
    #         confmap_gt = self.confmaps[seq_id][data_id] 
            
    #         # 👇 新增逻辑：如果开启了噪声通道，就调用我们刚才写的函数
    #         if self.noise_channel:
    #             confmap_gt = add_noise_channel_3d(confmap_gt, self.dataset, self.config_dict)
    #         else:
    #             # 否则就只保留目标类别
    #             confmap_gt = confmap_gt[:self.n_class]
            
    #         data_dict['anno'] = dict(
    #             obj_infos=[self.obj_infos[seq_id][data_id]],
    #             confmaps=confmap_gt.astype(np.float32),
    #         )
    #     else:
    #         data_dict['anno'] = None

    #     return data_dict