import torch
import numpy as np
import xarray as xr
import argparse
from datetime import datetime, timedelta
from torch.utils.data import TensorDataset, DataLoader
from NowcastNet_cut import GenNet, EvoNet
import os

def generate_time_series(start_time, interval):
    time_interval = timedelta(minutes=interval) 
    times = [start_time + k * time_interval for k in np.arange(30)]  
    return times

# 模型固定 10 通道（10 帧）输入
REQUIRED_INPUT_FRAMES = 10


def read_and_norm(file):
    ds = xr.open_dataset(file)
    input_data = ds.CREF.values  # (T, lat, lon)
    lat = ds.lat.values
    lon = ds.lon.values
    ds.close()

    n_frames = input_data.shape[0]
    if n_frames > REQUIRED_INPUT_FRAMES:
        input_data = input_data[:REQUIRED_INPUT_FRAMES]
    elif n_frames < REQUIRED_INPUT_FRAMES:
        # 不足 10 帧时用最邻近时间补齐：缺的帧用最后一帧重复；若无任何帧则用 0 补齐
        repeat = REQUIRED_INPUT_FRAMES - n_frames
        if n_frames == 0:
            input_data = np.zeros((REQUIRED_INPUT_FRAMES,) + input_data.shape[1:], dtype=input_data.dtype)
        else:
            last_frame = input_data[-1:]
            padding = np.repeat(last_frame, repeat, axis=0)
            input_data = np.concatenate([input_data, padding], axis=0)

    x_max = 60
    input_data = input_data / x_max
    input_data = torch.tensor(input_data, dtype=torch.float32)  # 与模型权重一致，避免 DoubleTensor vs FloatTensor 报错
    input_data = input_data.unsqueeze(0)

    label_data = torch.zeros((1, 30, 256, 256), dtype=torch.float32)
    return input_data, label_data, lat, lon


def predict(model, model_gen, dataloader, device):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    model.eval()
    model_gen.eval()
    
    output = []
    with torch.no_grad():
        for batch_id, (x_data, y_data) in enumerate(dataloader):
            x_data = x_data.cuda(non_blocking=True)
            y_data = y_data.cuda(non_blocking=True)
        
            _, x_pre, _ = model(x_data, 'nearest')
            gen_result = model_gen(x_data, x_pre)
            output.append(gen_result.cpu().detach().numpy())
            
    return output

if __name__ == '__main__':

    # ---------------------------
    # 参数解析
    # ---------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--start_str", type=str, required=True)
    parser.add_argument("--end_str", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--sta_name", type=str, required=True)
    parser.add_argument("--batch_size", type=int, required=True, help="batch size")

    args = parser.parse_args()
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device is {device}")
    model_gen = GenNet().cuda()
    
    # ---------------------------
    # 推理
    # ---------------------------
    input_path = os.path.join(args.data_dir, f'CREF_{args.start_str}_{args.sta_name}.nc')
    input_path = os.path.abspath(input_path)
    print(f"[step2 ncn] 输入文件(雷达 NC): {input_path}")
    if not os.path.isfile(input_path):
        print(f"[step2 ncn] 错误: 上述文件不存在，Step2 将无法读取")
    x, y, lat, lon = read_and_norm(input_path)

    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset,
                            batch_size=args.batch_size,
                            shuffle=False,
                            drop_last=True,
                            )
    
    # [更换模型] Step2 短临预报权重文件名；与 dome/jisuan 的 step2 保持一致
    pre_model_path = os.path.join(args.model_dir, 'epoch_49_NowcastNet_2D_new_cut.pth')
    gen_model_path = os.path.join(args.model_dir, 'epoch_199_gen.pth')
    print(f"[step2 ncn] 权重文件: {os.path.abspath(pre_model_path)}")
    print(f"[step2 ncn] 权重文件: {os.path.abspath(gen_model_path)}")

    model = EvoNet().cuda()
    model.load_state_dict(torch.load(pre_model_path, weights_only=True))

    model_gen = GenNet().cuda()
    model_gen.load_state_dict(torch.load(gen_model_path, weights_only=True)) 
    
    output = predict(model=model,
                     model_gen=model_gen,
                     dataloader=dataloader,
                     device=device
                     )


    # ---------------------------
    # 数据保存
    # ---------------------------
    pre_norm = np.concatenate([o.squeeze(0) for o in output], axis=0)   # (T,256,256)
    pre = pre_norm * 60

    start = datetime.strptime(args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1)
    end = datetime.strptime(args.end_str, "%Y%m%d%H%M%S") + timedelta(hours=3)
    times_seris = generate_time_series(start, interval=6) 

    ds = xr.Dataset(
        {
            "CREF": (("time", "lat", "lon"), pre)
        },
        coords={
            "time": times_seris,
            "lat": lat,     
            "lon": lon
        }
    )
    start_str_pre = start.strftime("%Y%m%d%H%M%S") 
    end_str_pre = end.strftime("%Y%m%d%H%M%S") 
    save_path = os.path.join(args.save_dir, f'CREF_PRE_{start_str_pre}_{args.sta_name}.nc')
    ds.to_netcdf(save_path)
    print("Saved to", save_path)
    
