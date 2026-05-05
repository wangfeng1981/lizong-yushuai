import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime, timedelta
import json

from BiLSTM import ImprovedBiLSTM


def read_and_norm(file_input, norm_data):
    df_ref = pd.read_csv(file_input)
    time = df_ref['Time'].values
    ref = df_ref['CREF'].to_numpy()
    x_mean = norm_data["x_mean"]
    x_std = norm_data["x_std"]
    ref_norm = (ref - x_mean) / x_std
    ref_seq = ref_norm.reshape(-1, 20, 1)
    input_data = torch.tensor(ref_seq, dtype=torch.float32)
    # 程引中的仰角（若有），供频段缩放使用
    elevation = df_ref['Elevation'].to_numpy() if 'Elevation' in df_ref.columns else None
    return input_data, time, elevation


def predict(model, dataloader, device):
    model.eval()
    output = []
    for batch_data in dataloader:
        (batch_x,) = batch_data
        batch_x = batch_x.to(device)
        batch_out = model(batch_x)
        output.append(batch_out.cpu().detach().numpy())
    return output


# ---------- ITU-R P.838-3 频段缩放（与 new 一致）----------
def _coeff(freq, a, b, c, m, ck):
    log_f = np.log10(freq)
    return 10 ** (np.sum(a * np.exp(-((log_f - b) / c) ** 2)) + m * log_f + ck)


def _alpha(freq, a, b, c, m, ca):
    log_f = np.log10(freq)
    return np.sum(a * np.exp(-((log_f - b) / c) ** 2)) + m * log_f + ca


def itu838_coefficients(freq_ghz: float, elevation_deg, pol_tilt_deg: float = 45.0):
    elevation_deg = np.asarray(elevation_deg, dtype=np.float64)
    _KH_A = np.array([-5.33980, -0.35351, -0.23789, -0.94158])
    _KH_B = np.array([-0.10008, 1.26970, 0.86036, 0.64552])
    _KH_C = np.array([1.13098, 0.45400, 0.15354, 0.16817])
    _KH_MK, _KH_CK = -0.18961, 0.71147
    _KV_A = np.array([-3.80595, -3.44965, -0.39902, 0.50167])
    _KV_B = np.array([0.56934, -0.22911, 0.73042, 1.07319])
    _KV_C = np.array([0.81061, 0.51059, 0.11899, 0.27195])
    _KV_MK, _KV_CK = -0.16398, 0.63297
    _AH_A = np.array([-0.14318, 0.29591, 0.32177, -5.37610, 16.1721])
    _AH_B = np.array([1.82442, 0.77564, 0.63773, -0.96230, -3.29980])
    _AH_C = np.array([-0.55187, 0.19822, 0.13164, 1.47828, 3.43990])
    _AH_MA, _AH_CA = 0.67849, -1.95537
    _AV_A = np.array([-0.07771, 0.56727, -0.20238, -48.2991, 48.5833])
    _AV_B = np.array([2.33840, 0.95545, 1.14520, 0.791669, 0.791459])
    _AV_C = np.array([-0.76284, 0.54039, 0.26809, 0.116226, 0.116479])
    _AV_MA, _AV_CA = -0.053739, 0.83433
    k_h = _coeff(freq_ghz, _KH_A, _KH_B, _KH_C, _KH_MK, _KH_CK)
    k_v = _coeff(freq_ghz, _KV_A, _KV_B, _KV_C, _KV_MK, _KV_CK)
    a_h = _alpha(freq_ghz, _AH_A, _AH_B, _AH_C, _AH_MA, _AH_CA)
    a_v = _alpha(freq_ghz, _AV_A, _AV_B, _AV_C, _AV_MA, _AV_CA)
    cos2 = (
        np.cos(np.radians(elevation_deg)) ** 2
        * np.cos(np.radians(2.0 * pol_tilt_deg))
    )
    k = (k_h + k_v + (k_h - k_v) * cos2) / 2.0
    alpha = (
        k_h * a_h + k_v * a_v
        + (k_h * a_h - k_v * a_v) * cos2
    ) / (2.0 * k)
    return k, alpha


def scale_rain_attenuation(A_src, src_freq_ghz, dst_freq_ghz, elevation_deg, pol_tilt_deg: float = 45.0):
    A_src = np.asarray(A_src, dtype=np.float64)
    elevation_deg = np.asarray(elevation_deg, dtype=np.float64)
    if elevation_deg.shape != A_src.shape:
        raise ValueError("elevation_deg must have same shape as A_src")
    k_src, alpha_src = itu838_coefficients(src_freq_ghz, elevation_deg, pol_tilt_deg)
    k_dst, alpha_dst = itu838_coefficients(dst_freq_ghz, elevation_deg, pol_tilt_deg)
    R_eff = np.power(np.maximum(A_src, 0.0) / k_src, 1.0 / alpha_src)
    A_dst = k_dst * np.power(R_eff, alpha_dst)
    return A_dst


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--json_dir", type=str, default="", help="optional: json file to write Atten into; if omitted only CSV")
    parser.add_argument("--start_str", type=str, required=True, help="start time YYYYmmddHHMMSS")
    parser.add_argument("--sta_name", type=str, required=True)
    parser.add_argument("--freq_ghz", type=float, default=38.0, help="frequency in GHz; 38 = no scaling")
    parser.add_argument("--batch_size", type=int, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device is {device}")

    start = datetime.strptime(args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1)
    start_str_pre = start.strftime("%Y%m%d%H%M%S")
    file_input = os.path.join(args.data_dir, f'CREF_PRE_{start_str_pre}_{args.sta_name}.csv')
    # [更换模型] 雨衰：归一化文件与权重文件名
    norm_file = os.path.join(args.model_dir, "norm.npz")
    norm_data = np.load(norm_file)

    x, time, elevation_from_csv = read_and_norm(file_input, norm_data)
    dataset = TensorDataset(x)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=True)

    model_path = os.path.join(args.model_dir, 'final_model.pth')
    checkpoint = torch.load(model_path, weights_only=False)
    norm_params = checkpoint['norm_params']
    args_saved = checkpoint.get('args', {})
    model = ImprovedBiLSTM(
        n_class=1,
        n_hidden=args_saved.get('hidden_size', 64),
        n_layer=args_saved.get('n_layer', 2),
        dropout_rate=args_saved.get('dropout', 0.1),
        out_dim=1,
        ref_low=norm_params['ref_low_norm'],
        ref_high=norm_params['ref_high_norm'],
        x_mean=norm_params['x_mean'],
        x_std=norm_params['x_std'],
        y_mean=norm_params['y_mean'],
        y_std=norm_params['y_std'],
        atten_max=args_saved.get('atten_max', 20.0),
        ref_suppress=args_saved.get('ref_suppress', 5.0),
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    y_mean = norm_params['y_mean']
    y_std = norm_params['y_std']
    atten_max = args_saved.get('atten_max', 19.0)

    output = predict(model=model, dataloader=dataloader, device=device)
    pre_norm = np.concatenate([o.squeeze(-1) for o in output], axis=0)
    pre_norm = pre_norm.reshape(-1)
    pre = pre_norm * y_std + y_mean
    pre = np.clip(pre, 0.0, atten_max)

    # 频段缩放：非 38 GHz 时从 38 GHz 换算到目标频段，仰角来自程引（CSV 的 Elevation 列）
    if args.freq_ghz != 38.0:
        if elevation_from_csv is not None and len(elevation_from_csv) == len(pre):
            ele_arr = np.asarray(elevation_from_csv, dtype=np.float64)
        else:
            ele_arr = np.full(pre.shape, 25.0)
        pre = scale_rain_attenuation(
            pre, src_freq_ghz=38.0, dst_freq_ghz=args.freq_ghz,
            elevation_deg=ele_arr, pol_tilt_deg=45.0
        )

    save_path = os.path.join(args.save_dir, f'Atten_PRE_{start_str_pre}_{args.sta_name}.csv')
    df = pd.DataFrame({"Time": time, "Atten": pre})

    if args.json_dir and os.path.isfile(args.json_dir):
        with open(args.json_dir, 'r', encoding='utf-8') as f:
            geo_data = json.load(f)
        features = geo_data.get('features', [])
        for i, feature in enumerate(features):
            if i < len(df):
                feature['properties']['Atten'] = float(df.loc[i, 'Atten'])

    df.to_csv(save_path, index=False)
    print("Saved as", save_path)
