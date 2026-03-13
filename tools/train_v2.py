import os
import time
import json
import argparse
import numpy as np

import torch
torch.cuda.set_device(1)  # 指定使用 GPU 1
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from cruw import CRUW

# 👇 魔改 1：导入我们自己写的双雷达数据集
from rodnet.datasets.DualRadarDataset import DualRadarDataset
from rodnet.datasets.collate_functions import cr_collate
from rodnet.core.radar_processing import chirp_amp
from rodnet.utils.solve_dir import create_dir_for_new_model
from rodnet.utils.load_configs import load_configs_from_file, parse_cfgs, update_config_dict
from rodnet.utils.visualization import visualize_train_img


def parse_args():
    parser = argparse.ArgumentParser(description='Train RODNet.')
    parser.add_argument('--config', type=str, help='configuration file path')
    parser.add_argument('--sensor_config', type=str, default='sensor_config_rod2021')
    parser.add_argument('--data_dir', type=str, default='./data/', help='directory to the prepared data')
    parser.add_argument('--log_dir', type=str, default='./checkpoints/', help='directory to save trained model')
    parser.add_argument('--resume_from', type=str, default=None, help='path to the trained model')
    parser.add_argument('--save_memory', action="store_true", help="use customized dataloader to save memory")
    parser.add_argument('--use_noise_channel', action="store_true", help="use noise channel or not")

    parser = parse_cfgs(parser)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    config_dict = load_configs_from_file(args.config)
    config_dict = update_config_dict(config_dict, args)

    dataset = CRUW(data_root=config_dict['dataset_cfg']['base_root'], sensor_config_name=args.sensor_config)
    radar_configs = dataset.sensor_cfg.radar_cfg
    range_grid = dataset.range_grid
    angle_grid = dataset.angle_grid

    model_cfg = config_dict['model_cfg']
    
    # 👇 魔改 2：加入我们轻量级的 3D U-Net 模型选项
    if model_cfg['type'] == 'UNet3D':
        from rodnet.models import RODNetUNet3D as RODNet
    elif model_cfg['type'] == 'CDC':
        from rodnet.models import RODNetCDC as RODNet
    # ... (省略其他原有的模型分支，以保持代码简洁)
    else:
        raise NotImplementedError

    if not os.path.exists(args.log_dir):
        os.makedirs(args.log_dir)
    train_model_path = args.log_dir

    cp_path = None
    epoch_start = 0
    iter_start = 0
    if args.resume_from is not None and os.path.exists(args.resume_from):
        cp_path = args.resume_from
        model_dir, model_name = create_dir_for_new_model(model_cfg['name'], train_model_path)
    else:
        model_dir, model_name = create_dir_for_new_model(model_cfg['name'], train_model_path)

    train_viz_path = os.path.join(model_dir, 'train_viz')
    if not os.path.exists(train_viz_path):
        os.makedirs(train_viz_path)

    writer = SummaryWriter(model_dir)
    save_config_dict = {'args': vars(args), 'config_dict': config_dict}
    config_json_name = os.path.join(model_dir, 'config-' + time.strftime("%Y%m%d-%H%M%S") + '.json')
    with open(config_json_name, 'w') as fp:
        json.dump(save_config_dict, fp)
    train_log_name = os.path.join(model_dir, "train.log")
    with open(train_log_name, 'w'): pass

    n_class = dataset.object_cfg.n_class
    n_epoch = config_dict['train_cfg']['n_epoch']
    batch_size = config_dict['train_cfg']['batch_size']
    lr = config_dict['train_cfg']['lr']

    print("Building dataloader ...")

    # 👇 魔改 3：使用我们新写的 DualRadarDataset
    if not args.save_memory:
        crdata_train = DualRadarDataset(data_dir=args.data_dir, dataset=dataset, config_dict=config_dict, split='train',
                                        noise_channel=args.use_noise_channel)
        seq_names = crdata_train.seq_names
        index_mapping = crdata_train.index_mapping
        dataloader = DataLoader(crdata_train, batch_size, shuffle=True, num_workers=0, collate_fn=cr_collate)
    else:
        # 如果需要 save_memory，你后续也可以写一个 DualRadarDatasetSM
        raise NotImplementedError("Save memory mode not yet implemented for DualRadarDataset")

    if args.use_noise_channel:
        n_class_train = n_class + 1
    else:
        n_class_train = n_class

    print("Building model ... (%s)" % model_cfg)
    
    # 👇 魔改 4：实例化 UNet3D，并严格遵守任务书使用 MSE (均方误差) 损失函数
    if model_cfg['type'] == 'UNet3D':
        # 这里假设 in_channels 是多普勒维度的长度，通常配置在 config_dict 中，若无则给默认值 64
        in_dop_channels = model_cfg.get('in_channels', 64) 
        rodnet = RODNet(in_channels=in_dop_channels, n_class=n_class_train).cuda()
        criterion = nn.MSELoss()  # 严格契合任务书的“平方误差回归”要求！
    else:
        # 其他老模型还是用 BCELoss
        rodnet = RODNet(in_channels=2, n_class=n_class_train).cuda()
        criterion = nn.BCELoss()
        
    optimizer = optim.Adam(rodnet.parameters(), lr=lr)
    scheduler = StepLR(optimizer, step_size=config_dict['train_cfg']['lr_step'], gamma=0.1)

    iter_count = 0
    loss_ave = 0

    if cp_path is not None:
        checkpoint = torch.load(cp_path)
        rodnet.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch_start = checkpoint['epoch'] + 1
        iter_start = checkpoint['iter'] + 1
        loss_ave = checkpoint.get('loss_ave', 0)
        iter_count = checkpoint.get('iter_count', 0)

    print("Model name: %s" % model_name)
    print("Training dataset length: %d" % len(crdata_train))
    print("Batch size: %d" % batch_size)

    for epoch in range(epoch_start, n_epoch):
        tic_load = time.time()

        for iter, data_dict in enumerate(dataloader):
            if not data_dict['status']:
                print("Warning: Loading data failed! Skip this iteration")
                tic_load = time.time()
                continue

            # data 形状: [B, Doppler, Range, Azimuth, Elevation]
            # confmap_gt 形状: [B, n_class_train, Range, Azimuth, Elevation]
            data = data_dict['radar_data']
            image_paths = data_dict['image_paths']
            confmap_gt = data_dict['anno']['confmaps']

            tic = time.time()
            optimizer.zero_grad()
            
            # 前向传播
            confmap_preds = rodnet(data.float().cuda())

            # 计算 MSE Loss
            loss_confmap = criterion(confmap_preds, confmap_gt.float().cuda())
            
            # 反向传播
            loss_confmap.backward()
            optimizer.step()
            tic_back = time.time()

            loss_ave = np.average([loss_ave, loss_confmap.item()], weights=[iter_count, 1])

            if iter % config_dict['train_cfg']['log_step'] == 0:
                load_time = tic - tic_load
                back_time = tic_back - tic
                print('epoch %2d, iter %4d: loss: %.4f (%.4f) | load time: %.2f | back time: %.2f' %
                      (epoch + 1, iter + 1, loss_confmap.item(), loss_ave, load_time, back_time))
                with open(train_log_name, 'a+') as f_log:
                    f_log.write('epoch %2d, iter %4d: loss: %.4f (%.4f) | load time: %.2f | back time: %.2f\n' %
                                (epoch + 1, iter + 1, loss_confmap.item(), loss_ave, load_time, back_time))

                writer.add_scalar('loss/loss_all', loss_confmap.item(), iter_count)
                writer.add_scalar('loss/loss_ave', loss_ave, iter_count)
                writer.add_scalar('time/time_load', load_time, iter_count)
                writer.add_scalar('time/time_back', back_time, iter_count)
                writer.add_scalar('param/param_lr', scheduler.get_last_lr()[0], iter_count)

                # 👇 魔改 5：可视化降维处理
                # 原来的可视化函数只支持 2D BEV 图。既然我们现在是 3D 立方体，
                # 我们就在多普勒和俯仰角 (Elevation) 维度上取最大值 (Max Projection)，投影回 2D BEV
                confmap_pred_np = confmap_preds.cpu().detach().numpy()
                confmap_gt_np = confmap_gt.cpu().detach().numpy()

                # 对 Elevation 维度 (axis=4) 取最大值，降维到 (B, n_class, Range, Azimuth)
                pred_bev = np.max(confmap_pred_np, axis=4)
                gt_bev = np.max(confmap_gt_np, axis=4)
                
                # 获取雷达输入数据的 2D 投影，用于画背景图 (对 Doppler 和 Elevation 取最大值)
                radar_bev = np.max(data.numpy()[0], axis=(0, 3)) # 取第一条数据

                fig_name = os.path.join(train_viz_path, '%03d_%010d_%06d.png' % (epoch + 1, iter_count, iter + 1))
                img_path = image_paths[0][0]
                
                visualize_train_img(fig_name, img_path, radar_bev,
                                    pred_bev[0, :n_class],  # 取第一条数据的目标通道
                                    gt_bev[0, :n_class])

            if (iter + 1) % config_dict['train_cfg']['save_step'] == 0:
                print("saving current model ...")
                status_dict = {
                    'model_name': model_name,
                    'epoch': epoch + 1,
                    'iter': iter + 1,
                    'model_state_dict': rodnet.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss_confmap.item(),
                    'loss_ave': loss_ave,
                    'iter_count': iter_count,
                }
                save_model_path = '%s/epoch_%02d_iter_%010d.pkl' % (model_dir, epoch + 1, iter_count + 1)
                torch.save(status_dict, save_model_path)

            iter_count += 1
            tic_load = time.time()

        print("saving current epoch model ...")
        status_dict = {
            'model_name': model_name,
            'epoch': epoch,
            'iter': iter,
            'model_state_dict': rodnet.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss_confmap.item(),
            'loss_ave': loss_ave,
            'iter_count': iter_count,
        }
        save_model_path = '%s/epoch_%02d_final.pkl' % (model_dir, epoch + 1)
        torch.save(status_dict, save_model_path)
        scheduler.step()

    print('Training Finished.')