import os
import argparse
import numpy as np
import xarray as xr
from datetime import datetime, timedelta

from tqdm import tqdm

import torch
from torch.utils.data import TensorDataset, DataLoader
# from accelerate import Accelerator  # 2026-04-01
# from accelerate.utils import set_seed  # 2026-04-01
from torchvision import transforms

# from utils.scale import Evaluator  # 2026-04-01
# from utils.scale import print_log  # 2026-04-01
# from utils.metrics import Evaluator  # 2026-04-01
from utils.tools import print_log  # 2026-04-01

try:  # 2026-04-01
    from accelerate import Accelerator as HFAccelerator  # 2026-04-01
    from accelerate.utils import set_seed as hf_set_seed  # 2026-04-01
    HAS_ACCELERATE = True  # 2026-04-01
except ModuleNotFoundError:  # 2026-04-01
    HFAccelerator = None  # 2026-04-01
    HAS_ACCELERATE = False  # 2026-04-01

    def hf_set_seed(seed):  # 2026-04-01
        torch.manual_seed(seed)  # 2026-04-01
        np.random.seed(seed)  # 2026-04-01
        if torch.cuda.is_available():  # 2026-04-01
            torch.cuda.manual_seed_all(seed)  # 2026-04-01


class DummyAccelerator:  # 2026-04-01
    def __init__(self):  # 2026-04-01
        self.is_main_process = True  # 2026-04-01
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 2026-04-01

    def prepare(self, *objects):  # 2026-04-01
        return objects if len(objects) > 1 else objects[0]  # 2026-04-01

    def gather(self, tensor):  # 2026-04-01
        return tensor  # 2026-04-01

    def wait_for_everyone(self):  # 2026-04-01
        return None  # 2026-04-01


def create_parser():
    parser = argparse.ArgumentParser(description='Radar Prediction Inference')

    # --------------- Basic ---------------
    parser.add_argument('--backbone', default='phydnet', type=str,
                        help='backbone model: simvp, phydnet')
    parser.add_argument('--use_diff', action="store_true", default=True,
                        help='Whether use diffusion framework')
    parser.add_argument("--seed", type=int, default=0,
                        help='Random seed') # 注意修改
    parser.add_argument("--ddim_sampling_eta", type=int, default=0) # 注意修改



    # --------------- Dataset ---------------
    parser.add_argument("--data_path", type=str, required=True,
                        help="dataset path")
    parser.add_argument("--sta_name", type=str, required=True,
                        help="Station name")
    parser.add_argument("--start_str", type=str, required=True,
                        help="Start time")    
    parser.add_argument("--img_size", type=int, default=128,
                        help="image size")
    parser.add_argument("--img_channel", type=int, default=1,
                        help="channel of image")
    parser.add_argument("--seq_len", type=int, default=25,
                        help="sequence length")
    parser.add_argument("--frames_in", type=int, default=5,
                        help="number of input frames")
    parser.add_argument("--frames_out", type=int, default=20,
                        help="number of output frames")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="number of workers for data loader")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="batch size for inference")
    parser.add_argument("--thresholds", type=int, nargs='+',
                        default=[20, 30, 35, 40], help="Ref thresholds")
    parser.add_argument("--pixel_scale", type=int, default=60,
                        help="Ref maximum value")



    # --------------- Inference ---------------
    parser.add_argument("--ckpt_milestone", type=str, required=True,
                        help="path to checkpoint file (.pt)")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="directory to save results")
    parser.add_argument("--save_images", action="store_true", default=True,
                        help="whether to save visualization images")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="maximum number of samples to process (None for all)")

    args = parser.parse_args()
    return args


class Inferencer:
    """模型推理类"""

    def __init__(self, args):
        self.args = args
        hf_set_seed(args.seed)  # 2026-04-01

        self.accelerator = HFAccelerator() if HAS_ACCELERATE else DummyAccelerator()  # 2026-04-01
        os.makedirs(args.output_dir, exist_ok=True)

        print_log("=" * 60)
        print_log("           Radar Prediction Inference")
        print_log("=" * 60)

        self._load_data()
        self._build_model()
        self._load_checkpoint()

        self.model, self.test_loader = self.accelerator.prepare(
            self.model, self.test_loader
        )
        if not HAS_ACCELERATE:  # 2026-04-01
            self.model = self.model.to(self.device)  # 2026-04-01

        print_log(f"Device: {self.device}")

        self.run_evaluation()

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    @property
    def device(self):
        return self.accelerator.device

    @staticmethod
    def _pad_time_frames(arr, need, spatial_shape):
        """
        与 step2_ncn_infer 一致：时间维不足时用末帧重复补齐；0 帧时用 0 填满。
        arr: (T, lat, lon)
        """
        arr = np.asarray(arr)
        n = arr.shape[0]
        if n >= need:
            return arr[:need]
        if n == 0:
            return np.zeros((need,) + spatial_shape, dtype=np.float64)
        repeat = need - n
        last = arr[-1:]
        pad = np.repeat(last, repeat, axis=0)
        return np.concatenate([arr, pad], axis=0)

    def _load_data(self):
        print_log("Loading dataset...")

        # ================== 新增代码 ================== #
        dataset_dir = os.path.join(self.args.data_path, f'CREF_{self.args.start_str}_{self.args.sta_name}.nc')
        dataset_dir = os.path.abspath(dataset_dir)
        print_log(f"[step2 diffcast] 输入文件(雷达 NC): {dataset_dir}")
        if not os.path.isfile(dataset_dir):
            print_log(f"[step2 diffcast] 错误: 上述文件不存在，Step2 将无法读取")
        ds = xr.open_dataset(dataset_dir)
        input_data = ds.CREF.values # 5帧数据
        input_data = input_data[-5:, :, :]
        lat = ds.lat.values
        lon = ds.lon.values

        self.lat_sub = np.linspace(lat[0], lat[-1], self.args.img_size)
        self.lon_sub = np.linspace(lon[0], lon[-1], self.args.img_size)

        x_max = 60
        input_data = np.expand_dims(input_data, axis=0)

        # Resize 128 * 128
        transform = transforms.Compose([transforms.Resize((self.args.img_size, self.args.img_size))])
        frames = torch.from_numpy(input_data / x_max).float()  # 2026-04-01
        frames = transform(frames)


        # frames = torch.tensor(frames.unsqueeze(2))
        frames = frames.unsqueeze(2).contiguous().float()  # 2026-04-01
      
        test_dataset = TensorDataset(frames)
        self.test_loader = DataLoader(test_dataset, batch_size=self.args.batch_size,
                                      shuffle=False, drop_last=True
                                      )

        self.thresholds = self.args.thresholds
        self.scale_value = self.args.pixel_scale


    def _build_model(self):
        print_log("Building model...")

        if self.args.backbone == 'simvp':
            from models.simvp import get_model
            kwargs = {
                "in_shape": (self.args.img_channel, self.args.img_size, self.args.img_size),
                "T_in": self.args.frames_in,
                "T_out": self.args.frames_out,
            }
            model = get_model(**kwargs)

        elif self.args.backbone == 'phydnet':
            from models.phydnet import get_model
            kwargs = {
                "in_shape": (self.args.img_channel, self.args.img_size, self.args.img_size),
                "T_in": self.args.frames_in,
                "T_out": self.args.frames_out,
                "device": self.device
            }
            model = get_model(**kwargs)
        else:
            raise NotImplementedError(f"Unknown backbone: {self.args.backbone}")

        if self.args.use_diff:
            from diffcast import get_model
            kwargs = {
                'img_channels': self.args.img_channel,
                'dim': 64,
                'dim_mults': (1, 2, 4, 8),
                'T_in': self.args.frames_in,
                'T_out': self.args.frames_out,
                'sampling_timesteps': 250,
                'ddim_sampling_eta': self.args.ddim_sampling_eta, # DDIM 随机性 (0=确定性, 1=完全随机, 0~1 → 部分随机)
            }
            diff_model = get_model(**kwargs)
            diff_model.load_backbone(model)
            model = diff_model

        self.model = model


        total_params = sum(p.numel() for p in self.model.parameters())
        # print_log(f"Model Parameters: {total_params / 1e6:.2f}M")

    def _load_checkpoint(self):
        """加载模型权重"""
        # print_log(f"Loading checkpoint from {self.args.ckpt_milestone}...")

        ckpt_milestone_path = os.path.join(self.args.ckpt_milestone, 'diffcast_phydnet_sevir128.pt')
        print_log(f"[step2 diffcast] 权重文件: {os.path.abspath(ckpt_milestone_path)}")
        checkpoint = torch.load(ckpt_milestone_path, map_location=self.device)

        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace('module.', '') if k.startswith('module.') else k
            new_state_dict[name] = v

        self.model.load_state_dict(new_state_dict)


    @torch.no_grad()
    def predict_batch(self, radar_input):
        """
        对单个batch进行预测

        Args:
            radar_input: 输入数据 [B, T, C, H, W]
        """

        # radar_input = radar_input.to(self.device).float()  # 2026-04-01
        model_device = next(self.model.parameters()).device  # 2026-04-01
        radar_input = radar_input.to(model_device).float()  # 2026-04-01
        radar_pred, _ = self.model.predict(radar_input, compute_loss=False)
        radar_pred = self.accelerator.gather(radar_pred).detach().cpu().numpy()

        pred_list = [radar_pred[i] for i in range(len(radar_pred))]
        pred_array = np.array(pred_list, dtype=np.float64)
        return pred_array

    def generate_time_series(self, start_time, interval):
        time_interval = timedelta(minutes=interval) 
        times = [start_time + k * time_interval for k in np.arange(20)]  
        return times

    def run_evaluation(self):
        """运行完整评估"""

        self.model.eval()

        sample_count = 0
        radar_pred_list = []
        for batch_idx, batch in enumerate(tqdm(self.test_loader, desc='Inference', disable=not self.is_main)):
            # 预测
            radar_pred = self.predict_batch(batch[0])

            # 所有 GPU 进程上的radar_pred聚合到一起
            # radar_pred = self.accelerator.gather(radar_pred)

            print("batch_idx: ", batch_idx, radar_pred.shape)
            radar_pred_list.append(radar_pred)


        radar_pred_array = np.array(radar_pred_list)  # (T,128,128)
        radar_pred_array = radar_pred_array * 60

        start = datetime.strptime(self.args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1) # 加入参数中
        times_seris = self.generate_time_series(start, interval=6) 
        print("radar_pred_array ", radar_pred_array.shape)

        ds = xr.Dataset(
            {
                "CREF": (("time", "lat", "lon"), radar_pred_array[0,0,:,0,:,:])
            },
            coords={
                "time": times_seris,
                "lat": self.lat_sub,     
                "lon": self.lon_sub
            }
        )
        start_str_pre = start.strftime("%Y%m%d%H%M%S") 
        save_path = os.path.join(self.args.output_dir, f'CREF_PRE_{start_str_pre}_{self.args.sta_name}.nc')
        ds.to_netcdf(save_path)
        print("The results are saved as", save_path)

        self.accelerator.wait_for_everyone()

        return

if __name__ == '__main__':
    args = create_parser()
    inferencer = Inferencer(args)

