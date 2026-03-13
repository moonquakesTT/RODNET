dataset_cfg = dict(
    dataset_name='ROD2021',
    base_root="/home/zhouhaoyi/zhy/RODNet/data",
    data_root="/home/zhouhaoyi/zhy/RODNet/data/sequences",
    anno_root="/home/zhouhaoyi/zhy/RODNet/data/annotations",
    anno_ext='.txt',
    train=dict(
        subdir='train',
    ),
    valid=dict(
        subdir='valid',
        seqs=[],
    ),
    test=dict(
        subdir='test',
    ),
    demo=dict(
        subdir='demo',
        seqs=[],
    ),
)

# 👇 魔改 1：模型配置切换到我们写的 UNet3D
model_cfg = dict(
    type='UNet3D',                # 告诉 train.py 去实例化 RODNetUNet3D
    name='rodnet-unet3d-4d',      # 保存权重的文件夹名字
    in_channels=2,               # 【关键】雷达的多普勒(Doppler)通道数，CRUW数据集通常是 64
    max_dets=20,
    peak_thres=0.3,               # 由于我们改成了 MSE (0~1)，这个阈值可以保持 0.3 或更高
    ols_thres=0.3,
)

confmap_cfg = dict(
    # 这里保留原有的配置，如果你后续想把俯仰角 (Elevation) 的半径也写进配置，
    # 可以在这里加字段，比如 'confmap_esigmas': {'car': 2.0, ...}
    confmap_sigmas={
        'pedestrian': 15,
        'cyclist': 20,
        'car': 30,
    },
    confmap_sigmas_interval={
        'pedestrian': [5, 15],
        'cyclist': [8, 20],
        'car': [10, 30],
    },
    confmap_length={
        'pedestrian': 1,
        'cyclist': 2,
        'car': 3,
    }
)

train_cfg = dict(
    n_epoch=10,          # 3D 卷积参数多，可能需要多一点 epoch 收敛
    # 👇 魔改 2：调小 Batch Size！
    # 3D 张量 (B, 64, R, A, E) 非常巨大！先设为 4 测试，如果不报 OOM 再慢慢往上加
    batch_size=8,        
    lr=0.0001,           # 默认学习率可以稍微放大一点试试，或者保持你的 0.00001
    lr_step=5,
    # 👇 魔改 3：win_size 设为 1
    # 我们是单帧 4D 输入，不需要原本通过时间堆叠序列的做法
    win_size=1,          
    train_step=1,
    train_stride=4,
    log_step=10,         # 打印日志稍微频繁点，方便看 loss 降没降
    save_step=1000,
)

test_cfg = dict(
    test_step=1,
    test_stride=8,
    rr_min=1.0,  
    rr_max=20.0,  
    ra_min=-60.0, 
    ra_max=60.0,  
)