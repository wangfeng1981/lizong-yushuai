import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime, timedelta
import json
import re
from BiLSTM import ImprovedBiLSTM


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_id(name, value):
    if not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"invalid {name}: {value}")
    return value


def _safe_join(base_dir, *parts):
    base_abs = os.path.abspath(base_dir)
    target_abs = os.path.abspath(os.path.join(base_abs, *parts))
    if os.path.commonpath([base_abs, target_abs]) != base_abs:
        raise ValueError(f"path traversal blocked: {target_abs}")
    return target_abs


def _is_allowed_json_file(path):
    lower = path.lower()
    return lower.endswith(".json") or lower.endswith(".geojson")

def read_and_norm(file_input, norm_data, low_satellite=False):
    """low_satellite: 点数不足 20 时用 0 补到 20 再送入模型，返回 (input_tensor, time_array, n_actual)。"""
    df_ref = pd.read_csv(file_input)
    if "Time" not in df_ref.columns or "CREF" not in df_ref.columns:
        df_ref = pd.read_csv(file_input, skiprows=1, names=["Time", "CREF"], header=None)
    time_arr = df_ref["Time"].values
    ref = df_ref["CREF"].to_numpy()
    n_actual = len(ref)

    x_mean = norm_data["x_mean"]
    x_std = norm_data["x_std"]
    ref_norm = (ref - x_mean) / x_std

    if low_satellite and n_actual < 20:
        # 用 0（原始 CREF=0）补到 20；归一化后补值对应 (0-x_mean)/x_std
        pad_val_norm = (0.0 - x_mean) / x_std
        ref_padded = np.pad(ref_norm, (0, 20 - n_actual), mode="constant", constant_values=pad_val_norm)
        ref_seq = ref_padded.reshape(1, 20, 1)
    else:
        ref_seq = ref_norm.reshape(-1, 20, 1)

    input_data = torch.tensor(ref_seq, dtype=torch.float32)
    return input_data, time_arr, n_actual

def predict(model, dataloader, device):
    model.eval()
    
    output = []
    for batch_data in dataloader:
        (batch_x,) = batch_data
        batch_x = batch_x.to(device)
        batch_out = model(batch_x)
        output.append(batch_out.cpu().detach().numpy())
    return output


def cref_arrays_to_input(cref_values, norm_data, low_satellite=False):
    """从 CREF 数组构造模型输入，不读 CSV。返回 (input_tensor, n_actual)。"""
    ref = np.asarray(cref_values, dtype=np.float64).ravel()
    n_actual = len(ref)
    x_mean = norm_data["x_mean"]
    x_std = norm_data["x_std"]
    ref_norm = (ref - x_mean) / x_std
    if low_satellite and n_actual < 20:
        # 用 0（原始 CREF=0）补到 20；归一化后补值对应 (0-x_mean)/x_std
        pad_val_norm = (0.0 - x_mean) / x_std
        ref_padded = np.pad(ref_norm, (0, 20 - n_actual), mode="constant", constant_values=pad_val_norm)
        ref_seq = ref_padded.reshape(1, 20, 1)
    else:
        ref_seq = ref_norm.reshape(-1, 20, 1)
    return torch.tensor(ref_seq, dtype=torch.float32), n_actual


def predict_atten_from_cref_arrays(cref_values, time_arr, norm_data, model, device, low_satellite=False, batch_size=1):
    """
    内存 CREF 序列直接推理 Atten，不读写 CSV。
    返回 (time_arr, atten_values)，均为可下标序列（list 或 ndarray）。
    """
    x, n_actual = cref_arrays_to_input(cref_values, norm_data, low_satellite=low_satellite)
    dataset = TensorDataset(x)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    output = predict(model=model, dataloader=dataloader, device=device)
    y_mean = norm_data["y_mean"]
    y_std = norm_data["y_std"]
    pre_norm = np.concatenate([o.squeeze(-1) for o in output], axis=0).reshape(-1)
    pre = pre_norm * y_std + y_mean
    if low_satellite and n_actual < 20:
        pre = pre[:n_actual]
        time_arr = list(time_arr)[:n_actual] if hasattr(time_arr, "__getitem__") else np.asarray(time_arr)[:n_actual]
    return time_arr, pre


# ---------- ITU-R P.838-3 频率缩放（用于 Q/Ka 成对频段衰减）----------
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


def _itu_coeff(freq, a, b, c, m, ck):
    log_f = np.log10(freq)
    return 10 ** (np.sum(a * np.exp(-((log_f - b) / c) ** 2)) + m * log_f + ck)


def _itu_alpha(freq, a, b, c, m, ca):
    log_f = np.log10(freq)
    return np.sum(a * np.exp(-((log_f - b) / c) ** 2)) + m * log_f + ca


def itu838_coefficients(freq_ghz, elevation_deg, pol_tilt_deg=45.0):
    """ITU-R P.838-3: 计算 k, α。elevation_deg 可为标量或与雨衰同形状数组。"""
    elevation_deg = np.asarray(elevation_deg, dtype=np.float64)
    k_h = _itu_coeff(freq_ghz, _KH_A, _KH_B, _KH_C, _KH_MK, _KH_CK)
    k_v = _itu_coeff(freq_ghz, _KV_A, _KV_B, _KV_C, _KV_MK, _KV_CK)
    a_h = _itu_alpha(freq_ghz, _AH_A, _AH_B, _AH_C, _AH_MA, _AH_CA)
    a_v = _itu_alpha(freq_ghz, _AV_A, _AV_B, _AV_C, _AV_MA, _AV_CA)
    cos2 = np.cos(np.radians(elevation_deg)) ** 2 * np.cos(np.radians(2.0 * pol_tilt_deg))
    k = (k_h + k_v + (k_h - k_v) * cos2) / 2.0
    alpha = (k_h * a_h + k_v * a_v + (k_h * a_h - k_v * a_v) * cos2) / (2.0 * k)
    return k, alpha


def scale_rain_attenuation(A_src, src_freq_ghz, dst_freq_ghz, elevation_deg, pol_tilt_deg=45.0):
    """
    将源频段雨衰转换为目标频段雨衰。elevation_deg 可为标量（整条链路用同一仰角）。
    """
    A_src = np.asarray(A_src, dtype=np.float64)
    elevation_deg = np.asarray(elevation_deg, dtype=np.float64)
    if elevation_deg.ndim == 0 or elevation_deg.size == 1:
        ele = float(elevation_deg.flat[0])
    else:
        ele = elevation_deg
    k_src, alpha_src = itu838_coefficients(src_freq_ghz, ele, pol_tilt_deg)
    k_dst, alpha_dst = itu838_coefficients(dst_freq_ghz, ele, pol_tilt_deg)
    R_eff = np.power(np.maximum(A_src, 0.0) / np.asarray(k_src), 1.0 / np.asarray(alpha_src))
    A_dst = np.asarray(k_dst) * np.power(R_eff, np.asarray(alpha_dst))
    return A_dst


# 频段名 -> 主频 (GHz)，模型训练在 38 GHz (Q)
FREQ_GHZ = {"Q": 38.0, "Ka": 30.0, "Ku": 14.0, "V": 50.0}
SEQ_LEN = 20  # [Sonar][重复字面量] 统一序列长度字面量


def load_atten_model(model_dir, device):
    """
    加载雨衰模型：仅支持新版 checkpoint（final_model.pth 或 best_model.pth，含 norm_params、model_state_dict）。
    返回 (model, norm_data)。
    """
    model_dir = os.path.abspath(model_dir)
    # [更换模型] 雨衰：可选 norm.npz；权重见下方 ckpt_name
    norm_file = os.path.join(model_dir, "norm.npz")
    # [更换模型] 雨衰 checkpoint 文件名（含 norm_params、model_state_dict）
    for ckpt_name in ("final_model.pth", "best_model.pth"):
        ckpt_path = os.path.join(model_dir, ckpt_name)
        if not os.path.isfile(ckpt_path):
            continue
        try:
            checkpoint = torch.load(ckpt_path, weights_only=False, map_location=device)
            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                continue
            norm_params = checkpoint.get("norm_params") or {}
            args_saved = checkpoint.get("args", {})
            model = ImprovedBiLSTM(
                n_class=1,
                n_hidden=args_saved.get("hidden_size", 64),
                n_layer=args_saved.get("n_layer", 2),
                dropout_rate=args_saved.get("dropout", 0.1),
                out_dim=1,
                ref_low=norm_params.get("ref_low_norm", 20.0),
                ref_high=norm_params.get("ref_high_norm", 30.0),
                x_mean=norm_params.get("x_mean", 0.0),
                x_std=norm_params.get("x_std", 1.0),
                y_mean=norm_params.get("y_mean", 0.0),
                y_std=norm_params.get("y_std", 1.0),
                atten_max=args_saved.get("atten_max", 20.0),
                ref_suppress=args_saved.get("ref_suppress", 5.0),
            )
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model = model.to(device)
            if os.path.isfile(norm_file):
                norm_data = np.load(norm_file)
            else:
                defaults = {"x_mean": 0.0, "y_mean": 0.0, "x_std": 1.0, "y_std": 1.0}
                norm_data = {k: float(norm_params.get(k, defaults[k])) for k in ("x_mean", "x_std", "y_mean", "y_std")}
            print(f"[雨衰模型] 使用新版 ImprovedBiLSTM: {ckpt_name}")
            return model, norm_data
        except Exception:
            continue
    raise FileNotFoundError(
        f"未找到新版雨衰模型: {model_dir} 下需有 final_model.pth 或 best_model.pth（含 norm_params、model_state_dict），旧版 model_150.pth 已不再支持"
    )


def _build_cref_csv_path(data_dir, start_str_pre, sta_name, satellite=None):
    """[Sonar][复杂度] 统一输入 CREF CSV 路径拼装。"""
    if satellite:
        return _safe_join(data_dir, f"CREF_PRE_{start_str_pre}_{sta_name}_{satellite}.csv")
    return _safe_join(data_dir, f"CREF_PRE_{start_str_pre}_{sta_name}.csv")


def _build_atten_csv_path(save_dir, start_str_pre, sta_name, satellite=None):
    """[Sonar][复杂度] 统一输出 Atten CSV 路径拼装。"""
    if satellite:
        return _safe_join(save_dir, f"Atten_PRE_{start_str_pre}_{sta_name}_{satellite}.csv")
    return _safe_join(save_dir, f"Atten_PRE_{start_str_pre}_{sta_name}.csv")


def predict_atten_batch(cref_arrays_list, time_arrays_list, norm_data, model, device, low_satellite_list):
    """
    多条链路 CREF 序列一次批量推理 Atten，减少 GPU 调用次数。
    cref_arrays_list: list of (cref_array,); time_arrays_list: list of time arrays;
    low_satellite_list: list of bool. 返回 list of (time_arr, atten_arr)。
    """
    if not cref_arrays_list:
        return []
    tensors = []
    n_actuals = []
    for cref_arr, low_sat in zip(cref_arrays_list, low_satellite_list):
        x, n_actual = cref_arrays_to_input(cref_arr, norm_data, low_satellite=low_sat)
        tensors.append(x)
        n_actuals.append(n_actual)
    batch_x = torch.cat(tensors, dim=0)
    model.eval()
    with torch.no_grad():
        out = model(batch_x.to(device))
    pre_norm = out.cpu().numpy().squeeze(-1)
    y_mean = norm_data["y_mean"]
    y_std = norm_data["y_std"]
    pre = pre_norm * y_std + y_mean
    results = []
    for i, (time_arr, n_actual, low_sat) in enumerate(zip(time_arrays_list, n_actuals, low_satellite_list)):
        t = np.asarray(time_arr) if not hasattr(time_arr, "__getitem__") else time_arr
        p = pre[i]
        if low_sat and n_actual < SEQ_LEN:
            p = p[:n_actual]
            t = t[:n_actual] if hasattr(t, "__getitem__") else np.asarray(t)[:n_actual]
        results.append((t, p))
    return results


if __name__ == '__main__':
    
    # ---------------------------
    # 参数解析
    # ---------------------------
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_dir", type=str, required=True) # 
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--json_dir", type=str, nargs="+", required=True, help="json file path(s); multiple = batch, model loaded once")
    parser.add_argument("--start_str", type=str, required=True, help="start time YYYYmmddHHMM")
    parser.add_argument("--sta_name", type=str, required=True)
    parser.add_argument("--satellite", type=str, default=None, help="single JSON mode: satellite name; batch mode ignored")
    parser.add_argument("--low_satellite", action="store_true", help="single JSON mode: LEO flag; batch mode: read from each JSON")
    parser.add_argument("--batch_size", type=int, required=True, help="batch size")
    
    args = parser.parse_args()
    json_paths = [os.path.abspath(p) for p in (args.json_dir if isinstance(args.json_dir, list) else [args.json_dir])]
    sta_name = _validate_id("sta_name", args.sta_name)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device is {device}")
    
    model, norm_data = load_atten_model(args.model_dir, device)
    start = datetime.strptime(args.start_str, "%Y%m%d%H%M%S") + timedelta(hours=1)
    start_str_pre = start.strftime("%Y%m%d%H%M%S")
    
    for json_path in json_paths:
        if not _is_allowed_json_file(json_path):
            continue
        if not os.path.isfile(json_path):
            continue
        base = os.path.basename(json_path).replace(".geojson", "").replace(".json", "")
        satellite = None
        if base.startswith("L_") and len(base.split("_")) >= 4:
            candidate = base.split("_")[3]
            if _SAFE_ID_RE.fullmatch(candidate):
                satellite = candidate
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                geo = json.load(f)
            low_sat = (geo.get("satelliteType") == "LOW")
        except Exception:
            low_sat = getattr(args, "low_satellite", False)
        if len(json_paths) == 1 and args.satellite is not None:
            satellite = _validate_id("satellite", args.satellite)
        if len(json_paths) == 1 and getattr(args, "low_satellite", False):
            low_sat = True
        
        file_input = _build_cref_csv_path(args.data_dir, start_str_pre, sta_name, satellite)
        if not os.path.isfile(file_input):
            continue
        x, time_arr, n_actual = read_and_norm(file_input, norm_data, low_satellite=low_sat)
        dataset = TensorDataset(x)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
        output = predict(model=model, dataloader=dataloader, device=device)
        y_mean = norm_data["y_mean"]
        y_std = norm_data["y_std"]
        pre_norm = np.concatenate([o.squeeze(-1) for o in output], axis=0)
        pre_norm = pre_norm.reshape(-1)
        pre = pre_norm * y_std + y_mean
        if low_sat and n_actual < SEQ_LEN:
            pre = pre[:n_actual]
            time_arr = time_arr[:n_actual]
        save_path = _build_atten_csv_path(args.save_dir, start_str_pre, sta_name, satellite)
        df = pd.DataFrame({"Time": time_arr, "Atten": pre})
        df.to_csv(save_path, index=False)
        print("Saved as", save_path)
