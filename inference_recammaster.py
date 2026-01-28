import sys
import torch
import torch.nn as nn
from torchvision.transforms import functional as F
from diffsynth import ModelManager, WanVideoReCamMasterPipeline, save_video, VideoData
import torch, os, imageio, argparse
from torchvision.transforms import v2
from einops import rearrange
import pandas as pd
import torchvision
from PIL import Image
import numpy as np
import json
import os, re, json, random

def resize_videodata_to_square_1280(video, size: int = 1280, pil_resample=Image.BICUBIC):
    """
    Resize video to (size,size).

    Supports:
      1) list[PIL.Image]  (your current case) -> returns list[PIL.Image]
      2) torch.Tensor with shape (T,C,H,W) or (C,T,H,W) -> returns tensor same layout
      3) VideoData-like object with .frames/.video tensor field -> returns same object with resized tensor

    Notes:
      - For list[PIL], uses PIL resize.
      - For tensors, uses bilinear interpolation.
    """

    # ----------------------------
    # Case 1: list of PIL images
    # ----------------------------
    if isinstance(video, list) and len(video) > 0 and isinstance(video[0], Image.Image):
        return [im.resize((size, size), resample=pil_resample) for im in video]

    # ----------------------------
    # Case 2: torch tensor
    # ----------------------------
    if torch.is_tensor(video):
        x = video
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor video, got {tuple(x.shape)}")

        # normalize to (T,C,H,W)
        orig_layout = "TCHW"
        if x.shape[0] in (1, 3) and x.shape[1] > 1:
            # (C,T,H,W) -> (T,C,H,W)
            x = x.permute(1, 0, 2, 3).contiguous()
            orig_layout = "CTHW"

        dtype0, device0 = x.dtype, x.device
        x_rs = F.interpolate(x.float(), size=(size, size), mode="bilinear", align_corners=False)
        x_rs = x_rs.to(dtype=dtype0, device=device0)

        if orig_layout == "CTHW":
            x_rs = x_rs.permute(1, 0, 2, 3).contiguous()
        return x_rs

    # ----------------------------
    # Case 3: VideoData-like object (has tensor field)
    # ----------------------------
    attr = None
    frames = None
    for k in ["frames", "video", "tensor", "data"]:
        if hasattr(video, k):
            maybe = getattr(video, k)
            if torch.is_tensor(maybe):
                frames = maybe
                attr = k
                break

    if frames is not None:
        resized_frames = resize_videodata_to_square_1280(frames, size=size)
        # shallow copy if possible, else mutate in place
        try:
            out = type(video)(**getattr(video, "__dict__", {}))
        except Exception:
            out = video
        setattr(out, attr, resized_frames)
        return out

    raise TypeError(
        f"Unsupported video type: {type(video)}. "
        "Need list[PIL.Image] or torch.Tensor or VideoData-like object."
    )
class Camera(object):
    def __init__(self, c2w):
        c2w_mat = np.array(c2w).reshape(4, 4)
        self.c2w_mat = c2w_mat
        self.w2c_mat = np.linalg.inv(c2w_mat)

class TextVideoCameraDataset(torch.utils.data.Dataset):
    def __init__(self, base_path, metadata_path, args, max_num_frames=81, frame_interval=1, num_frames=81, height=480, width=832, is_i2v=False):
        self.base_path = base_path
        metadata = pd.read_csv(metadata_path)
        self.path = [os.path.join(base_path, "videos", file_name) for file_name in metadata["file_name"]]
        self.text = metadata["text"].to_list()
        
        self.max_num_frames = max_num_frames
        self.frame_interval = frame_interval
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.is_i2v = is_i2v
        self.args = args
        self.cam_type = self.args.cam_type
            
        self.frame_process = v2.Compose([
            v2.CenterCrop(size=(height, width)),
            v2.Resize(size=(height, width), antialias=True),
            v2.ToTensor(),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        
        
    def crop_and_resize(self, image):
        width, height = image.size
        scale = max(self.width / width, self.height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        return image


    def load_frames_using_imageio(self, file_path, max_num_frames, start_frame_id, interval, num_frames, frame_process):
        reader = imageio.get_reader(file_path)
        if reader.count_frames() < max_num_frames or reader.count_frames() - 1 < start_frame_id + (num_frames - 1) * interval:
            reader.close()
            return None
        
        frames = []
        first_frame = None
        for frame_id in range(num_frames):
            frame = reader.get_data(start_frame_id + frame_id * interval)
            frame = Image.fromarray(frame)
            frame = self.crop_and_resize(frame)
            if first_frame is None:
                first_frame = np.array(frame)
            frame = frame_process(frame)
            frames.append(frame)
        reader.close()

        frames = torch.stack(frames, dim=0)
        frames = rearrange(frames, "T C H W -> C T H W")

        if self.is_i2v:
            return frames, first_frame
        else:
            return frames


    def is_image(self, file_path):
        file_ext_name = file_path.split(".")[-1]
        if file_ext_name.lower() in ["jpg", "jpeg", "png", "webp"]:
            return True
        return False
    

    def load_video(self, file_path):
        start_frame_id = torch.randint(0, self.max_num_frames - (self.num_frames - 1) * self.frame_interval, (1,))[0]
        frames = self.load_frames_using_imageio(file_path, self.max_num_frames, start_frame_id, self.frame_interval, self.num_frames, self.frame_process)
        return frames


    def parse_matrix(self, matrix_str):
        rows = matrix_str.strip().split('] [')
        matrix = []
        for row in rows:
            row = row.replace('[', '').replace(']', '')
            matrix.append(list(map(float, row.split())))
        return np.array(matrix)


    def get_relative_pose(self, cam_params):
        abs_w2cs = [cam_param.w2c_mat for cam_param in cam_params]
        abs_c2ws = [cam_param.c2w_mat for cam_param in cam_params]

        cam_to_origin = 0
        target_cam_c2w = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, -cam_to_origin],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        abs2rel = target_cam_c2w @ abs_w2cs[0]
        ret_poses = [target_cam_c2w, ] + [abs2rel @ abs_c2w for abs_c2w in abs_c2ws[1:]]
        ret_poses = np.array(ret_poses, dtype=np.float32)
        return ret_poses


    def __getitem__(self, data_id):
        text = self.text[data_id]
        path = self.path[data_id]
        video = self.load_video(path)
        if video is None:
            raise ValueError(f"{path} is not a valid video.")
        num_frames = video.shape[1]
        assert num_frames == 81
        data = {"text": text, "video": video, "path": path}

        # load camera
        tgt_camera_path = os.path.join(self.base_path, "cameras", "camera_extrinsics.json")
        # tgt_camera_path = "./example_test_data_new/cameras/camera_extrinsics.json"
        with open(tgt_camera_path, 'r') as file:
            cam_data = json.load(file)

        cam_idx = list(range(num_frames))[::4]
        traj = [self.parse_matrix(cam_data[f"frame{idx}"][f"cam{int(self.cam_type):02d}"]) for idx in cam_idx]
        traj = np.stack(traj).transpose(0, 2, 1)
        c2ws = []
        for c2w in traj:
            c2w = c2w[:, [1, 2, 0, 3]]
            c2w[:3, 1] *= -1.
            c2w[:3, 3] /= 100
            c2ws.append(c2w)
        tgt_cam_params = [Camera(cam_param) for cam_param in c2ws]
        relative_poses = []
        for i in range(len(tgt_cam_params)):
            relative_pose = self.get_relative_pose([tgt_cam_params[0], tgt_cam_params[i]])
            # relative_poses.append(torch.as_tensor(relative_pose)[:,:3,:][1])
            pose = torch.as_tensor(relative_pose, dtype=torch.float32)[:, :3, :][1]  # (3,4)
            # pose[:, 3] *= 2.0

            relative_poses.append(pose)
        print(relative_poses)
        pose_embedding = torch.stack(relative_poses, dim=0)  # 21x3x4
        pose_embedding = rearrange(pose_embedding, 'b c d -> b (c d)')
        data['camera'] = pose_embedding.to(torch.bfloat16)
        return data
    

    def __len__(self):
        return len(self.path)

class TextVideoCameraDatasetNew(torch.utils.data.Dataset):
    """
    Inference dataset (MATCH training: DIRECT resize to 832x480).

    Returns dict:
      text: str
      video: (C,T,H,W) float tensor normalized to [-1,1] with H=480,W=832
      path: str
      tracks_src: dict with keys coords/visibs/intrinsics/extrinsics (F_lat, N, ...)
      tracks_tgt: same
      image_size_hw: tensor([H,W])
      src_cam_id: int

    NPZ:
      coords, visibs, intrinsics, extrinsics

    Resolution handling (NEW):
      - NPZ intrinsics are defined at npz_side x npz_side (default 518)
      - We DIRECT resize video to (height,width) = (480,832) (not keeping aspect ratio)
      - So we scale intrinsics by:
          sx = width / npz_side, sy = height / npz_side
        and NO crop offsets.
    """

    def __init__(
        self,
        base_path,
        metadata_path,
        args,
        max_num_frames=81,
        frame_interval=1,
        num_frames=81,
        height=480,
        width=832,
        is_i2v=False,
        # --- track/intrinsics alignment params ---
        latent_stride=4,            # 81 -> 21 (0,4,...,80)
        npz_side=518,               # NPZ intrinsics base resolution
        spatracker_folder="SpaTrackerV2",
    ):
        self.base_path = base_path
        metadata = pd.read_csv(metadata_path)

        self.path = [os.path.join(base_path, "videos", fn) for fn in metadata["file_name"]]
        self.text = metadata["text"].to_list()

        self.max_num_frames = int(max_num_frames)
        self.frame_interval = int(frame_interval)
        self.num_frames = int(num_frames)
        self.height = int(height)
        self.width = int(width)
        self.is_i2v = bool(is_i2v)
        self.args = args
        self.cam_type = int(self.args.cam_type)  # target cam id

        # 81 -> 21
        self.latent_stride = int(latent_stride)
        self.frame_idx = np.arange(0, self.num_frames, self.latent_stride)

        # intrinsics base
        self.npz_side = int(npz_side)
        self.spatracker_folder = spatracker_folder

        # DIRECT resize pipeline: Resize -> ToTensor -> Normalize
        self.frame_process = v2.Compose(
            [
                v2.Resize(size=(self.height, self.width), antialias=True),  # DIRECT to (480,832)
                v2.ToTensor(),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    # ----------------------------
    # video preprocess (DIRECT resize)
    # ----------------------------
    def load_frames_using_imageio(
        self, file_path, max_num_frames, start_frame_id, interval, num_frames, frame_process
    ):
        reader = imageio.get_reader(file_path)
        try:
            n = reader.count_frames()
            if n < max_num_frames or (n - 1) < start_frame_id + (num_frames - 1) * interval:
                reader.close()
                return None
        except Exception:
            pass

        frames = []
        first_frame = None

        for i in range(num_frames):
            frame = reader.get_data(start_frame_id + i * interval)  # HWC uint8
            frame = Image.fromarray(frame)

            # DIRECT resize to (height,width) for first_frame too (if needed)
            if first_frame is None:
                ff = F.resize(frame, (self.height, self.width),
                               interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
                               antialias=True)
                first_frame = np.array(ff)

            frame = frame_process(frame)  # (C,H,W) in [-1,1]
            frames.append(frame)

        reader.close()

        frames = torch.stack(frames, dim=0)               # (T,C,H,W)
        frames = rearrange(frames, "T C H W -> C T H W")  # (C,T,H,W)

        if self.is_i2v:
            return frames, first_frame
        return frames

    def load_video(self, file_path):
        start_frame_id = torch.randint(
            0, self.max_num_frames - (self.num_frames - 1) * self.frame_interval, (1,)
        )[0].item()
        return self.load_frames_using_imageio(
            file_path,
            self.max_num_frames,
            start_frame_id,
            self.frame_interval,
            self.num_frames,
            self.frame_process,
        )

    # ----------------------------
    # SpaTracker NPZ loading (pair-folder layout)
    # ----------------------------
    def _parse_cam_id_from_video_path(self, video_path: str) -> int:
        m = re.search(r"cam(\d+)", os.path.basename(video_path))
        if m is None:
            raise ValueError(f"Cannot parse camXX from video filename: {video_path}")
        return int(m.group(1))

    def _pair_dir_for_cams(self, video_dir: str, cam_a: int, cam_b: int) -> str:
        a, b = sorted([cam_a, cam_b])
        return os.path.join(video_dir, self.spatracker_folder, f"cam{a:02d}_cam{b:02d}")

    def _load_one_npz(self, npz_path: str) -> dict:
        """
        Load NPZ keys: coords, visibs, intrinsics, extrinsics
        Subsample time by self.frame_idx (81->21)
        Adjust intrinsics from npz_side -> DIRECT (height,width).
        """
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Missing NPZ: {npz_path}")

        d = np.load(npz_path)

        coords = d["coords"][self.frame_idx].astype(np.float32)        # (F_lat,N,3)
        visibs = d["visibs"][self.frame_idx].astype(np.float32)        # (F_lat,N,1) or (F_lat,N)
        intr   = d["intrinsics"][self.frame_idx].astype(np.float32)    # (F_lat,3,3) @ npz_side
        extr   = d["extrinsics"][self.frame_idx].astype(np.float32)    # (F_lat,4,4)

        if visibs.ndim == 2:
            visibs = visibs[..., None]  # -> (F_lat,N,1)

        # DIRECT resize K: (npz_side,npz_side) -> (width,height)
        sx = float(self.width) / float(self.npz_side)
        sy = float(self.height) / float(self.npz_side)

        intr_adj = intr.copy()
        intr_adj[:, 0, 0] *= sx  # fx
        intr_adj[:, 1, 1] *= sy  # fy
        intr_adj[:, 0, 2] *= sx  # cx
        intr_adj[:, 1, 2] *= sy  # cy

        return {
            "coords": torch.from_numpy(coords),          # (F_lat,N,3)
            "visibs": torch.from_numpy(visibs),          # (F_lat,N,1)
            "intrinsics": torch.from_numpy(intr_adj),    # (F_lat,3,3) @ (H=480,W=832)
            "extrinsics": torch.from_numpy(extr),        # (F_lat,4,4)
        }

    def _load_tracks_src_tgt(self, video_path: str, tgt_cam_id: int):
        src_cam_id = self._parse_cam_id_from_video_path(video_path)
        video_dir = os.path.dirname(video_path)  # .../videos

        if src_cam_id == tgt_cam_id:
            return None, None, src_cam_id

        # if not (src_cam_id == 3 or src_cam_id == 4 or src_cam_id == 7 or src_cam_id == 8):
        if not (src_cam_id == 7 or src_cam_id == 8):
            return None, None, src_cam_id

        pair_dir = self._pair_dir_for_cams(video_dir, src_cam_id, tgt_cam_id)

        npz_src = os.path.join(pair_dir, f"cam{src_cam_id:02d}.npz")
        npz_tgt = os.path.join(pair_dir, f"cam{tgt_cam_id:02d}.npz")
        print(f"src_cam_id: {src_cam_id}, tgt_cam_id: {tgt_cam_id}")
        print(f"[INFO]npz_src: {npz_src}, npz_tgt: {npz_tgt}")
        tracks_src = self._load_one_npz(npz_src)
        tracks_tgt = self._load_one_npz(npz_tgt)
        return tracks_src, tracks_tgt, src_cam_id

    # ----------------------------
    # main
    # ----------------------------
    def __getitem__(self, data_id):
        text = self.text[data_id]
        path = self.path[data_id]

        loaded = self.load_video(path)
        if loaded is None:
            raise ValueError(f"{path} is not a valid video.")
        if self.is_i2v:
            video, first_frame = loaded
        else:
            video = loaded

        num_frames = video.shape[1]
        assert num_frames == self.num_frames, f"Expected T={self.num_frames}, got {num_frames}"

        data = {"text": text, "video": video, "path": path}

        tracks_src, tracks_tgt, src_cam_id = self._load_tracks_src_tgt(path, self.cam_type)
        if tracks_src is None or tracks_tgt is None:
            return 0.0  # keep your behavior
        data["tracks_src"] = tracks_src
        data["tracks_tgt"] = tracks_tgt
        data["image_size_hw"] = torch.tensor([self.height, self.width], dtype=torch.int32)

        if self.is_i2v:
            data["first_frame"] = first_frame
        data["src_cam_id"] = src_cam_id
        return data

    def __len__(self):
        return len(self.path)

def parse_args():
    parser = argparse.ArgumentParser(description="ReCamMaster Inference")
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="./example_test_data",
        help="The path of the Dataset.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="./models/ReCamMaster/checkpoints/step20000.ckpt",
        help="Path to save the model.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="Path to save the results.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=1,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    parser.add_argument(
        "--cam_type",
        type=str,
        default=1,
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=5.0,
    )
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = parse_args()

    from diffsynth.models import model_manager as mm

    def _patched_load_model_from_single_file(
        state_dict,
        model_names,
        model_classes,
        model_resource,
        torch_dtype,
        device,
    ):
        """
        和 train 里一样的逻辑：
        - 支持 meta 初始化
        - 对 meta 参数先用 to_empty(device=...)
        - load_state_dict(strict=False, assign=True)，允许缺失 paired_track_conditioner.*
        """
        loaded_model_names, loaded_models = [], []

        for model_name, model_class in zip(model_names, model_classes):
            print(f"    model_name: {model_name} model_class: {model_class.__name__}")
            state_dict_converter = model_class.state_dict_converter()

            if model_resource == "civitai":
                state_dict_results = state_dict_converter.from_civitai(state_dict)
            elif model_resource == "diffusers":
                state_dict_results = state_dict_converter.from_diffusers(state_dict)
            else:
                state_dict_results = state_dict_converter.from_diffusers(state_dict)

            if isinstance(state_dict_results, tuple):
                model_state_dict, extra_kwargs = state_dict_results
                print(f"        This model is initialized with extra kwargs: {extra_kwargs}")
            else:
                model_state_dict, extra_kwargs = state_dict_results, {}

            torch_dtype_ = torch.float32 if extra_kwargs.get("upcast_to_float32", False) else torch_dtype

            # 1) 原来就是在 init_weights_on_device() 里构建模型（meta 模式）
            with mm.init_weights_on_device():
                model = model_class(**extra_kwargs)
            if hasattr(model, "eval"):
                model = model.eval()

            # 2) 有 meta 参数的话，先用 to_empty 在目标 device 上分配 storage
            has_meta = any(getattr(p, "is_meta", False) for p in model.parameters())
            if has_meta:
                model = model.to_empty(device=device)

            # 3) strict=False + assign=True，允许缺失你新加的 paired_track_conditioner.* 权重
            incompat = model.load_state_dict(model_state_dict, strict=False, assign=True)
            print("missing keys:", len(incompat.missing_keys))
            print("unexpected keys:", len(incompat.unexpected_keys))

            # 4) 最后统一转换 dtype + device
            model = model.to(dtype=torch_dtype_, device=device)

            loaded_model_names.append(model_name)
            loaded_models.append(model)

        return loaded_model_names, loaded_models

    # 真正替换掉 model_manager 里的实现
    mm.load_model_from_single_file = _patched_load_model_from_single_file

    # 1. Load Wan2.1 pre-trained models
    model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    model_manager.load_models([
        "models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors",
        "models/Wan-AI/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth",
        "models/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth",
    ])
    pipe = WanVideoReCamMasterPipeline.from_model_manager(model_manager, device="cuda")

    # 2. Initialize additional modules introduced in ReCamMaster
    dim=pipe.dit.blocks[0].self_attn.q.weight.shape[0]
    # for block in pipe.dit.blocks:
    #     block.projector = nn.Linear(dim, dim)
    #     block.projector.weight = nn.Parameter(torch.eye(dim))
    #     block.projector.bias = nn.Parameter(torch.zeros(dim))

    # 3. Load ReCamMaster checkpoint
    state_dict = torch.load(args.ckpt_path, map_location="cpu")
    pipe.dit.load_state_dict(state_dict, strict=False)
    pipe.to("cuda")
    pipe.to(dtype=torch.bfloat16)
    print("state_dict.keys():", state_dict.keys())
    output_dir = os.path.join(args.output_dir, f"cam_type{args.cam_type}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 4. Prepare test data (source video, target camera, target trajectory)
    dataset = TextVideoCameraDatasetNew(
        args.dataset_path,
        os.path.join(args.dataset_path, "metadata.csv"),
        args,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=False,
        batch_size=1,
        num_workers=args.dataloader_num_workers
    )

    # 5. Inference
    for batch_idx, batch in enumerate(dataloader):

        if batch == 0.0:
            continue
        target_text = batch["text"]
        source_video = batch["video"]
        tracks_src = batch["tracks_src"]
        tracks_tgt = batch["tracks_tgt"]
        src_cam_id = batch["src_cam_id"]
        print(f"src_cam_id: {src_cam_id}")

        video = pipe(
            prompt=target_text,
            negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
            source_video=source_video,
            tracks_src=tracks_src,
            tracks_tgt=tracks_tgt,
            cfg_scale=args.cfg_scale,
            num_inference_steps=50,
            seed=0, tiled=True
        )
        # import IPython; IPython.embed()
        video_1280 = resize_videodata_to_square_1280(video, size=1280)

        save_video(video_1280, os.path.join(output_dir, f"video{batch_idx}.mp4"), fps=15, quality=5)