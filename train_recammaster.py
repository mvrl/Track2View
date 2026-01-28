import copy
import os
import re
import torch, imageio, argparse
from torchvision.transforms import v2
from einops import rearrange
import lightning as pl
import pandas as pd
from diffsynth import WanVideoReCamMasterPipeline, ModelManager, load_state_dict
import torchvision
from PIL import Image
import numpy as np
import random
import json
import torch.nn as nn
import torch.nn.functional as F
import shutil
from tqdm import tqdm

import torch.utils.data
import cv2
from moviepy.editor import ImageSequenceClip
from matplotlib import cm
import matplotlib.pyplot as plt

# =========================
# NEW (minimal): rank/world helper
# =========================
def _get_rank_world():
    # torchrun / lightning / deepspeed envs
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    # slurm envs
    if "SLURM_PROCID" in os.environ and "SLURM_NTASKS" in os.environ:
        return int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    return 0, 1

def print_trainable_params(model, max_lines=None):
    total = 0
    lines = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            n = p.numel()
            total += n
            lines.append(
                f"{name:90s}  shape={tuple(p.shape)!s:18s}  "
                f"dtype={str(p.dtype):12s}  device={str(p.device):10s}  numel={n}"
            )
    print("\n==== Trainable parameters (requires_grad=True) ====")
    if max_lines is None:
        for s in lines:
            print(s)
    else:
        for s in lines[:max_lines]:
            print(s)
        if len(lines) > max_lines:
            print(f"... ({len(lines)-max_lines} more)")
    print(f"TOTAL trainable numel = {total}")
    return total



class TextVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_path,
        metadata_path,
        max_num_frames=81,
        frame_interval=1,
        num_frames=81,
        height=480,
        width=832,
        is_i2v=False,
    ):
        """
        方案 A:
          - 所有视频帧 / 图片直接 resize 到 (height, width)，不保持宽高比
          - intrinsics 在 ReCamMasterTrackTensorDataset 里用 sx, sy 线性缩放到 (width,height)
        """
        metadata = pd.read_csv(metadata_path)
        paths = [os.path.join(base_path, "train", file_name) for file_name in metadata["file_name"]]
        texts = metadata["text"].to_list()
        n = 3
        offset = 0
        print("n:", n, "offset:", offset)
        paths = paths[34000*n+offset:34000*(n+1)]
        texts = texts[34000*n+offset:34000*(n+1)]
        # 过滤掉已经有 .tensors.pth 的视频，避免重复 encode
        keep_paths, keep_texts = [], []
        cached = 0
        for p, t in zip(paths, texts):
            if os.path.exists(p + ".tensors.pth"):
                cached += 1
            else:
                keep_paths.append(p)
                keep_texts.append(t)

        self.path = keep_paths
        self.text = keep_texts

        print(f"{len(paths)} videos in metadata.")
        print(f"{cached} tensors already cached (filtered out).")
        print(f"{len(self.path)} remaining to process.")

        self.max_num_frames = max_num_frames
        self.frame_interval = frame_interval
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.is_i2v = is_i2v

        # 注意：这里不再做 CenterCrop / Resize，尺寸在 resize_to_hw 里统一处理
        self.frame_process = v2.Compose([
            v2.ToTensor(),
            v2.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5]),
        ])

    # -------------------------
    # 统一的 resize：直接拉伸到 (height, width)
    # -------------------------
    def resize_to_hw(self, image: Image.Image) -> Image.Image:
        """
        方案 A：直接 resize 到 (self.height, self.width)，不保持宽高比。
        """
        image = torchvision.transforms.functional.resize(
            image,
            size=(self.height, self.width),  # (H, W)
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
            antialias=True,
        )
        return image

    # -------------------------
    # 使用 imageio 读取视频帧
    # -------------------------
    def load_frames_using_imageio(
        self,
        file_path,
        max_num_frames,
        start_frame_id,
        interval,
        num_frames,
        frame_process,
    ):
        reader = imageio.get_reader(file_path)

        # 简单探测：确保能读到最后一帧
        try:
            last_id = start_frame_id + (num_frames - 1) * interval
            _ = reader.get_data(last_id)
        except Exception:
            reader.close()
            return None

        frames = []
        first_frame = None
        for frame_id in range(num_frames):
            frame = reader.get_data(start_frame_id + frame_id * interval)  # (H,W,3) uint8
            frame = Image.fromarray(frame).convert("RGB")

            # 方案 A：直接 resize 到 (height, width)
            frame = self.resize_to_hw(frame)

            # 只在 I2V 模式下保留第一帧的 numpy（已经 resize 过，H×W×3）
            if first_frame is None and self.is_i2v:
                first_frame = np.array(frame)

            # 再做 ToTensor + Normalize
            frame = frame_process(frame)
            frames.append(frame)

        reader.close()

        frames = torch.stack(frames, dim=0)          # (T,C,H,W)
        frames = rearrange(frames, "T C H W -> C T H W")

        if self.is_i2v:
            return frames, first_frame
        else:
            return frames

    def load_video(self, file_path):
        start_frame_id = 0
        return self.load_frames_using_imageio(
            file_path,
            self.max_num_frames,
            start_frame_id,
            self.frame_interval,
            self.num_frames,
            self.frame_process,
        )

    # -------------------------
    # 图片输入（仅 T2V 用）
    # -------------------------
    @staticmethod
    def is_image(file_path):
        file_ext_name = file_path.split(".")[-1]
        return file_ext_name.lower() in ["jpg", "jpeg", "png", "webp"]

    def load_image(self, file_path):
        frame = Image.open(file_path).convert("RGB")
        frame = self.resize_to_hw(frame)                 # 方案 A：直接 resize
        first_frame = np.array(frame) if self.is_i2v else None

        frame = self.frame_process(frame)                # (C,H,W) tensor
        frame = rearrange(frame, "C H W -> C 1 H W")     # (C,1,H,W)

        if self.is_i2v:
            # I2V 不应该走图片输入，这里仅做保险
            return frame, first_frame
        else:
            return frame

    # -------------------------
    # Dataset 接口
    # -------------------------
    def __getitem__(self, data_id):
        n = len(self.path)
        data_id = data_id % n

        while True:
            try:
                text = self.text[data_id]
                path = self.path[data_id]

                if self.is_image(path):
                    # 原代码逻辑：I2V 不支持 image-to-image 训练
                    if self.is_i2v:
                        raise ValueError(f"{path} is an image. I2V model doesn't support image-to-image training.")
                    video = self.load_image(path)
                else:
                    video = self.load_video(path)

                if self.is_i2v:
                    video, first_frame = video
                    data = {
                        "text": text,
                        "video": video,
                        "path": path,
                        # first_frame: 已经 resize 到 (height,width) 的 uint8(H,W,3)
                        "first_frame": first_frame,
                    }
                else:
                    data = {
                        "text": text,
                        "video": video,
                        "path": path,
                    }
                break
            except Exception as e:
                # 出错就换下一个 id，避免整个任务挂掉
                print(f"[TextVideoDataset] ERROR WHEN LOADING {self.path[data_id]}: {e}")
                data_id = (data_id + 1) % n

        return data

    def __len__(self):
        return len(self.path)



class LightningModelForDataProcess(pl.LightningModule):
    def __init__(self, text_encoder_path, vae_path, image_encoder_path=None, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        super().__init__()
        model_path = [text_encoder_path, vae_path]
        if image_encoder_path is not None:
            model_path.append(image_encoder_path)
        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        model_manager.load_models(model_path)
        self.pipe = WanVideoReCamMasterPipeline.from_model_manager(model_manager)

        self.tiler_kwargs = {"tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride}


    def test_step(self, batch, batch_idx):
        text, video, path = batch["text"][0], batch["video"], batch["path"][0]

        self.pipe.device = self.device
        if video is None:
            return

        pth_path = path + ".tensors.pth"
        if os.path.exists(pth_path):
            return

        # prompt
        prompt_emb = self.pipe.encode_prompt(text)

        # video
        video = video.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)

        # =========================
        # minimal: autocast for safety/perf
        # =========================
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
            latents = self.pipe.encode_video(video, **self.tiler_kwargs)[0]

            # image
            if "first_frame" in batch:
                first_frame = Image.fromarray(batch["first_frame"][0].cpu().numpy())
                _, _, num_frames, height, width = video.shape
                image_emb = self.pipe.encode_image(first_frame, num_frames, height, width)
            else:
                image_emb = {}

        data = {"latents": latents, "prompt_emb": prompt_emb, "image_emb": image_emb}

        # =========================
        # NEW (minimal): atomic save to avoid partial files if killed
        # =========================
        tmp_path = pth_path + f".tmp_rank{os.environ.get('SLURM_PROCID','0')}_{os.getpid()}"
        torch.save(data, tmp_path)
        os.replace(tmp_path, pth_path)



class Camera(object):
    def __init__(self, c2w):
        c2w_mat = np.array(c2w).reshape(4, 4)
        self.c2w_mat = c2w_mat
        self.w2c_mat = np.linalg.inv(c2w_mat)



class TensorDataset(torch.utils.data.Dataset):
    def __init__(self, base_path, metadata_path, steps_per_epoch):
        metadata = pd.read_csv(metadata_path)
        self.path = [os.path.join(base_path, "train", file_name) for file_name in metadata["file_name"]]
        print(len(self.path), "videos in metadata.")
        self.path = [i + ".tensors.pth" for i in self.path if os.path.exists(i + ".tensors.pth")]
        print(len(self.path), "tensors cached in metadata.")
        assert len(self.path) > 0
        self.steps_per_epoch = steps_per_epoch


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
        target_cam_c2w = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        abs2rel = target_cam_c2w @ abs_w2cs[0]
        ret_poses = [target_cam_c2w, ] + [abs2rel @ abs_c2w for abs_c2w in abs_c2ws[1:]]
        ret_poses = np.array(ret_poses, dtype=np.float32)
        return ret_poses


    def __getitem__(self, index):
        while True:
            try:
                data = {}
                data_id = torch.randint(0, len(self.path), (1,))[0]
                data_id = (data_id + index) % len(self.path)  # For fixed seed.
                path_tgt = self.path[data_id]
                data_tgt = torch.load(path_tgt, weights_only=True, map_location="cpu")

                # load the condition latent
                match = re.search(r'cam(\d+)', path_tgt)
                tgt_idx = int(match.group(1))
                cond_idx = random.randint(1, 10)
                while cond_idx == tgt_idx:
                    cond_idx = random.randint(1, 10)
                path_cond = re.sub(r'cam(\d+)', f'cam{cond_idx:02}', path_tgt)
                data_cond = torch.load(path_cond, weights_only=True, map_location="cpu")
                data['latents'] = torch.cat((data_tgt['latents'], data_cond['latents']), dim=1)
                data['prompt_emb'] = data_tgt['prompt_emb']
                data['image_emb'] = {}

                # load the target trajectory
                base_path = path_tgt.rsplit('/', 2)[0]
                tgt_camera_path = os.path.join(base_path, "cameras", "camera_extrinsics.json")
                with open(tgt_camera_path, 'r') as file:
                    cam_data = json.load(file)

                multiview_c2ws = []
                cam_idx = list(range(81))[::4]
                for view_idx in [cond_idx, tgt_idx]:
                    traj = [self.parse_matrix(cam_data[f"frame{idx}"][f"cam{view_idx:02d}"]) for idx in cam_idx]
                    traj = np.stack(traj).transpose(0, 2, 1)
                    c2ws = []
                    for c2w in traj:
                        c2w = c2w[:, [1, 2, 0, 3]]
                        c2w[:3, 1] *= -1.
                        c2w[:3, 3] /= 100
                        c2ws.append(c2w)
                    multiview_c2ws.append(c2ws)

                cond_cam_params = [Camera(cam_param) for cam_param in multiview_c2ws[0]]
                tgt_cam_params = [Camera(cam_param) for cam_param in multiview_c2ws[1]]

                relative_poses = []
                for i in range(len(tgt_cam_params)):
                    relative_pose = self.get_relative_pose([cond_cam_params[0], tgt_cam_params[i]])
                    relative_poses.append(torch.as_tensor(relative_pose)[:, :3, :][1])

                pose_embedding = torch.stack(relative_poses, dim=0)  # 21x3x4
                pose_embedding = rearrange(pose_embedding, 'b c d -> b (c d)')
                data['camera'] = pose_embedding.to(torch.bfloat16)
                break
            except Exception as e:
                print(f"ERROR WHEN LOADING: {e}")
                index = random.randrange(len(self.path))
        return data


    def __len__(self):
        return self.steps_per_epoch


class ReCamMasterTrackTensorDataset(torch.utils.data.Dataset):
    """
    Returns dict:
      latents: (16, 2*F_lat, H_lat, W_lat)   # target first, source second
      prompt_emb: as saved
      image_emb: {}
      tracks_tgt: dict with coords/visibs/intrinsics/extrinsics: (F_lat, N, ...)
      tracks_src: dict with coords/visibs/intrinsics/extrinsics: (F_lat, N, ...)
      image_size_hw: tensor([H,W])  # (480,832)
    """

    def __init__(
        self,
        base_path: str,
        metadata_path: str,
        steps_per_epoch: int,
        num_frames: int = 81,
        latent_stride: int = 4,            # 81 -> 21 (0,4,...,80)

        # train video size (what you want)
        train_h: int = 480,
        train_w: int = 832,

        # NPZ intrinsics base resolution (SpaTracker用的分辨率)
        npz_side: int = 518,

        spatracker_folder: str = "SpaTrackerV2",

        # ===== Visualization =====
        viz_enable: bool = False,
        viz_dir: str = "./dataset_viz",
        viz_fps: int = 10,
        viz_mode: str = "rainbow",         # "rainbow" | "cool"
        viz_linewidth: int = 4,
        viz_show_first_frame: int = 0,
        viz_every_n: int = 50,
        viz_max_save: int = 50,            # 0=unlimited
    ):
        import pandas as pd

        metadata = pd.read_csv(metadata_path)
        self.base_path = base_path

        self.path = []
        for fn in metadata["file_name"]:
            mp4 = os.path.join(base_path, "train", fn)  # .../videos/cam01.mp4
            tensors = mp4 + ".tensors.pth"
            spatrack_dir = os.path.join(os.path.dirname(mp4), spatracker_folder)
            if os.path.isfile(tensors) and os.path.isdir(spatrack_dir):
                self.path.append(tensors)

        print(len(self.path), "tensors cached in metadata.")
        assert len(self.path) > 0, "No cached .tensors.pth found."

        self.steps_per_epoch = steps_per_epoch
        self.num_frames = num_frames
        self.latent_stride = latent_stride
        self.train_h = train_h
        self.train_w = train_w
        self.npz_side = int(npz_side)
        self.spatracker_folder = spatracker_folder

        # indices for 81 -> 21
        self.frame_idx = np.arange(0, num_frames, latent_stride)

        # viz
        self.viz_enable = bool(viz_enable)
        self.viz_dir = viz_dir
        self.viz_fps = int(viz_fps)
        self.viz_mode = viz_mode
        self.viz_linewidth = int(viz_linewidth)
        self.viz_show_first_frame = int(viz_show_first_frame)
        self.viz_every_n = max(1, int(viz_every_n))
        self.viz_max_save = int(viz_max_save)
        self._viz_counter = 0
        self._viz_saved = 0

        if self.viz_mode == "rainbow":
            self._cmap = cm.get_cmap("gist_rainbow")
        else:
            self._cmap = cm.get_cmap("cool")

    # -------------------------
    # Path helpers
    # -------------------------
    def _scene_root_from_tensor_path(self, path_tensors: str) -> str:
        return path_tensors.rsplit("/", 2)[0]

    def _mp4_path_from_tensor_path(self, path_tensors: str) -> str:
        suffix = ".tensors.pth"
        if not path_tensors.endswith(suffix):
            raise ValueError(f"Unexpected tensor path suffix: {path_tensors}")
        return path_tensors[: -len(suffix)]

    # -------------------------
    # Video read + DIRECT resize to (832,480)
    # -------------------------
    @staticmethod
    def _read_video_rgb(path: str, T: int = 81) -> np.ndarray:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Error opening video: {path}")
        frames = []
        while cap.isOpened() and len(frames) < T:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(frames) == 0:
            raise RuntimeError(f"No frames read from: {path}")
        return np.stack(frames, axis=0).astype(np.uint8)  # (T,H,W,3)

    def _resize_video_to_train_hw(self, video_rgb: np.ndarray) -> np.ndarray:
        """
        DIRECT resize each frame to (train_w, train_h) = (832,480), ignoring aspect ratio.
        Input can be 1280x1280; output is (T,480,832,3).
        """
        T = video_rgb.shape[0]
        out = []
        for t in range(T):
            out.append(
                cv2.resize(video_rgb[t], (self.train_w, self.train_h), interpolation=cv2.INTER_AREA)
            )
        return np.stack(out, axis=0).astype(np.uint8)

    # -------------------------
    # NPZ loader + intrinsics adjust for DIRECT resize
    # -------------------------
    def _load_tracks_npz_pair(self, scene_root: str, src_idx: int, tgt_idx: int):
        """
        Loads tracks from:
          scene_root/videos/SpaTrackerV2/camAA_camBB/camAA.npz and camBB.npz

        IMPORTANT CHANGE:
        - We assume NPZ intrinsics are defined on base square resolution npz_side x npz_side (e.g., 518x518).
        - We DIRECT resize video to (train_w, train_h) (832x480), so we scale K by:
            sx = train_w / npz_side, sy = train_h / npz_side
          and NO crop offset.
        """
        a, b = sorted([src_idx, tgt_idx])
        pair_dir = os.path.join(scene_root, "videos", self.spatracker_folder, f"cam{a:02d}_cam{b:02d}")
        npz_a = os.path.join(pair_dir, f"cam{a:02d}.npz")
        npz_b = os.path.join(pair_dir, f"cam{b:02d}.npz")
        if not (os.path.exists(npz_a) and os.path.exists(npz_b)):
            raise FileNotFoundError(f"Missing NPZs: {npz_a} or {npz_b}")

        sx = float(self.train_w) / float(self.npz_side)
        sy = float(self.train_h) / float(self.npz_side)

        def load_one(npz_path: str):
            d = np.load(npz_path)

            coords = d["coords"][self.frame_idx].astype(np.float32)        # (F_lat,N,3) world
            visibs = d["visibs"][self.frame_idx].astype(np.float32)        # (F_lat,N,1)
            intr   = d["intrinsics"][self.frame_idx].astype(np.float32)    # (F_lat,3,3) base-res pixel K
            extr   = d["extrinsics"][self.frame_idx].astype(np.float32)    # (F_lat,4,4) world->cam

            if visibs.ndim == 2:
                visibs = visibs[..., None]

            # ---- DIRECT resize K:  (npz_side,npz_side) -> (train_w,train_h)
            intr_adj = intr.copy()
            intr_adj[:, 0, 0] *= sx  # fx
            intr_adj[:, 1, 1] *= sy  # fy
            intr_adj[:, 0, 2] *= sx  # cx
            intr_adj[:, 1, 2] *= sy  # cy

            return {
                "coords": torch.from_numpy(coords),         # (F_lat,N,3)
                "visibs": torch.from_numpy(visibs),         # (F_lat,N,1)
                "intrinsics": torch.from_numpy(intr_adj),   # (F_lat,3,3) for 832x480
                "extrinsics": torch.from_numpy(extr),       # (F_lat,4,4) world->cam
            }

        tracks_a = load_one(npz_a)
        tracks_b = load_one(npz_b)

        tracks_src = tracks_a if src_idx == a else tracks_b
        tracks_tgt = tracks_a if tgt_idx == a else tracks_b
        return tracks_src, tracks_tgt

    # -------------------------
    # Projection for visualization
    # -------------------------
    @staticmethod
    def _project_world_to_pixel(coords_w: np.ndarray, extr_w2c: np.ndarray, K: np.ndarray):
        """
        coords_w: (T,N,3) world
        extr_w2c: (T,4,4) world->cam
        K:        (T,3,3) pixel K in TRAIN (832x480) coordinates
        return uv: (T,N,2) in pixel coords
        """
        T, N, _ = coords_w.shape
        ones = np.ones((T, N, 1), dtype=np.float32)
        Xw_h = np.concatenate([coords_w.astype(np.float32), ones], axis=-1)  # (T,N,4)

        Xc_h = np.einsum("tij,tnj->tni", extr_w2c.astype(np.float32), Xw_h)  # (T,N,4)
        Xc = Xc_h[..., :3]
        z = Xc[..., 2].astype(np.float32)

        eps = 1e-8
        z_safe = np.where(np.abs(z) < eps, eps, z)
        x = Xc[..., 0] / z_safe
        y = Xc[..., 1] / z_safe

        fx = K[:, 0, 0][:, None]
        fy = K[:, 1, 1][:, None]
        cx = K[:, 0, 2][:, None]
        cy = K[:, 1, 2][:, None]

        u = fx * x + cx
        v = fy * y + cy
        uv = np.stack([u, v], axis=-1).astype(np.float32)
        return uv

    def _repeat_21_to_81(self, arr_21: np.ndarray) -> np.ndarray:
        out = []
        for i in range(arr_21.shape[0]):
            out.extend([arr_21[i]] * self.latent_stride)
        out = np.stack(out, axis=0)
        if out.shape[0] >= self.num_frames:
            out = out[: self.num_frames]
        else:
            pad = np.repeat(out[-1:, ...], self.num_frames - out.shape[0], axis=0)
            out = np.concatenate([out, pad], axis=0)
        return out

    def _draw_tracks_on_video(self, video_hw: np.ndarray, uv: np.ndarray, vis: np.ndarray, filename: str, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        T, H, W, _ = video_hw.shape
        N = uv.shape[1]

        # color per point (based on y at t=0)
        y0 = uv[0, :, 1]
        y_min, y_max = float(np.min(y0)), float(np.max(y0))
        norm = plt.Normalize(y_min, y_max if y_max > y_min else (y_min + 1.0))
        colors = np.zeros((N, 3), dtype=np.float32)
        for n in range(N):
            c = np.array(self._cmap(norm(float(y0[n])))[:3], dtype=np.float32) * 255.0
            colors[n] = c

        dotted = [frame.copy() for frame in video_hw]
        vis2 = vis[..., 0] if vis.ndim == 3 else vis  # (T,N)
        for t in range(T):
            for i in range(N):
                x = int(round(float(uv[t, i, 0])))
                y = int(round(float(uv[t, i, 1])))

                if x < 0 or x >= W or y < 0 or y >= H:
                    continue

                vis_ok = (vis2[t, i] > 0.5)

                cv2.circle(
                    dotted[t],
                    (x, y),
                    int(self.viz_linewidth * 2),
                    colors[i].tolist(),
                    thickness=(-1 if vis_ok else 2),   # ✅ vis>0.5 实心，否则空心
                    lineType=cv2.LINE_AA,
                )


        if self.viz_show_first_frame > 0 and T > 0:
            dotted = [dotted[0]] * self.viz_show_first_frame + dotted[1:]

        dotted_path = os.path.join(out_dir, f"{filename}_dotted_pred_track.mp4")
        ImageSequenceClip(dotted, fps=self.viz_fps).write_videofile(
            dotted_path, codec="libx264", fps=self.viz_fps, logger=None
        )

        compare = [np.concatenate([video_hw[t], dotted[t]], axis=1) for t in range(T)]
        compare_path = os.path.join(out_dir, f"{filename}_compare_left_orig_right_dots_pred_track.mp4")
        ImageSequenceClip(compare, fps=self.viz_fps).write_videofile(
            compare_path, codec="libx264", fps=self.viz_fps, logger=None
        )
        return compare

    def _maybe_visualize_pair(self, scene_root: str, src_idx: int, tgt_idx: int, mp4_src: str, mp4_tgt: str, tracks_src: dict, tracks_tgt: dict):
        if not self.viz_enable:
            return
        self._viz_counter += 1
        if (self._viz_counter % self.viz_every_n) != 0:
            return
        if self.viz_max_save > 0 and self._viz_saved >= self.viz_max_save:
            return

        pair_name = f"cam{src_idx:02d}_to_cam{tgt_idx:02d}"
        out_dir = os.path.join(self.viz_dir, os.path.basename(scene_root), pair_name, f"viz_{self._viz_saved:06d}")
        os.makedirs(out_dir, exist_ok=True)

        # load + DIRECT resize to 832x480
        v_src = self._resize_video_to_train_hw(self._read_video_rgb(mp4_src, T=self.num_frames))
        v_tgt = self._resize_video_to_train_hw(self._read_video_rgb(mp4_tgt, T=self.num_frames))

        # tracks are (F_lat=21)
        coords_src = tracks_src["coords"].cpu().numpy().astype(np.float32)
        E_src = tracks_src["extrinsics"].cpu().numpy().astype(np.float32)
        K_src = tracks_src["intrinsics"].cpu().numpy().astype(np.float32)
        V_src = tracks_src["visibs"].cpu().numpy().astype(np.float32)

        coords_tgt = tracks_tgt["coords"].cpu().numpy().astype(np.float32)
        E_tgt = tracks_tgt["extrinsics"].cpu().numpy().astype(np.float32)
        K_tgt = tracks_tgt["intrinsics"].cpu().numpy().astype(np.float32)
        V_tgt = tracks_tgt["visibs"].cpu().numpy().astype(np.float32)

        uv_src_21 = self._project_world_to_pixel(coords_src, E_src, K_src)
        uv_tgt_21 = self._project_world_to_pixel(coords_tgt, E_tgt, K_tgt)

        uv_src_81 = self._repeat_21_to_81(uv_src_21)
        uv_tgt_81 = self._repeat_21_to_81(uv_tgt_21)
        vis_src_81 = self._repeat_21_to_81(V_src)
        vis_tgt_81 = self._repeat_21_to_81(V_tgt)

        compare_tgt = self._draw_tracks_on_video(v_tgt, uv_tgt_81, vis_tgt_81, f"tgt_cam{tgt_idx:02d}", out_dir)
        compare_src = self._draw_tracks_on_video(v_src, uv_src_81, vis_src_81, f"src_cam{src_idx:02d}", out_dir)

        # 4-panel: top=tgt compare, bottom=src compare
        Tm = min(len(compare_tgt), len(compare_src))
        four_panel = [np.concatenate([compare_tgt[t], compare_src[t]], axis=0) for t in range(Tm)]
        four_path = os.path.join(out_dir, "compare_4panel_pred_track.mp4")
        ImageSequenceClip(four_panel, fps=self.viz_fps).write_videofile(
            four_path, codec="libx264", fps=self.viz_fps, logger=None
        )

        print(f"[VIZ] saved to: {out_dir}")
        self._viz_saved += 1

    # -------------------------
    # Dataset interface
    # -------------------------
    def __getitem__(self, index):
        """
        - choose tgt video from cached tensors
        - choose a random source cam != tgt
        - latents = cat(tgt, src)
        - load tracks_src/tracks_tgt
        - intrinsics are adjusted for DIRECT resize to (832x480)
        - optional visualization saved in 832x480
        """
        while True:
            try:
                data = {}
                data_id = torch.randint(0, len(self.path), (1,))[0].item()
                data_id = (data_id + index) % len(self.path)

                path_tgt = self.path[data_id]
                data_tgt = torch.load(path_tgt, weights_only=True, map_location="cpu")

                m = re.search(r'cam(\d+)', path_tgt)
                if m is None:
                    raise ValueError(f"Cannot parse camXX from {path_tgt}")
                tgt_idx = int(m.group(1))

                src_idx = random.randint(1, 10)
                while src_idx == tgt_idx:
                    src_idx = random.randint(1, 10)

                path_src = re.sub(r'cam(\d+)', f'cam{src_idx:02d}', path_tgt)
                data_src = torch.load(path_src, weights_only=True, map_location="cpu")

                # latents order: target first, source second
                data["latents"] = torch.cat((data_tgt["latents"], data_src["latents"]), dim=1)
                data["prompt_emb"] = data_tgt["prompt_emb"]
                data["image_emb"] = {}

                scene_root = self._scene_root_from_tensor_path(path_tgt)

                tracks_src, tracks_tgt = self._load_tracks_npz_pair(scene_root, src_idx, tgt_idx)

                data["tracks_src"] = tracks_src
                data["tracks_tgt"] = tracks_tgt
                data["image_size_hw"] = torch.tensor([self.train_h, self.train_w], dtype=torch.int32)

                if self.viz_enable:
                    mp4_tgt = self._mp4_path_from_tensor_path(path_tgt)
                    mp4_src = self._mp4_path_from_tensor_path(path_src)
                    self._maybe_visualize_pair(
                        scene_root=scene_root,
                        src_idx=src_idx,
                        tgt_idx=tgt_idx,
                        mp4_src=mp4_src,
                        mp4_tgt=mp4_tgt,
                        tracks_src=tracks_src,
                        tracks_tgt=tracks_tgt,
                    )

                return data

            except Exception as e:
                print(f"ERROR WHEN LOADING: {e}")
                index = random.randrange(len(self.path))

    def __len__(self):
        return self.steps_per_epoch


class LightningModelForTrain(pl.LightningModule):
    def __init__(
        self,
        dit_path,
        learning_rate=1e-5,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        resume_ckpt_path=None,
    ):
        super().__init__()

        # ==== 1) patch load_model_from_single_file ====
        # 目的：用 strict=False + to_empty 处理 meta tensor，并允许缺失 paired_track_conditioner.* 的 key
        from diffsynth.models import model_manager as mm

        def _patched_load_model_from_single_file(
            state_dict,
            model_names,
            model_classes,
            model_resource,
            torch_dtype,
            device,
        ):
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

                # 1) 和原逻辑一致：在 init_weights_on_device() 里构建模型（meta 模式）
                with mm.init_weights_on_device():
                    model = model_class(**extra_kwargs)
                if hasattr(model, "eval"):
                    model = model.eval()

                # 2) 如果有 meta 参数，先用 to_empty 实体化到目标 device
                has_meta = any(getattr(p, "is_meta", False) for p in model.parameters())
                if has_meta:
                    model = model.to_empty(device=device)

                # 3) strict=False + assign=True，允许缺失你新加的 paired_track_conditioner.* 权重
                incompat = model.load_state_dict(model_state_dict, strict=False, assign=True)
                print("missing keys:", len(incompat.missing_keys))
                print("unexpected keys:", len(incompat.unexpected_keys))

                # 4) 统一转换 dtype + device
                model = model.to(dtype=torch_dtype_, device=device)

                loaded_model_names.append(model_name)
                loaded_models.append(model)

            return loaded_model_names, loaded_models

        mm.load_model_from_single_file = _patched_load_model_from_single_file
        # ==== patch 结束 ====

        # ==== 2) 用 ModelManager 加载预训练 DiT ====
        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        if os.path.isfile(dit_path):
            model_manager.load_models([dit_path])
        else:
            dit_path = dit_path.split(",")
            model_manager.load_models(dit_path)

        self.pipe = WanVideoReCamMasterPipeline.from_model_manager(model_manager)
        self.pipe.scheduler.set_timesteps(1000, training=True)

        # ==== 3) 如果有 resume_ckpt，再覆盖一次（只覆盖匹配到的 key）====
        if resume_ckpt_path is not None:
            state_dict = torch.load(resume_ckpt_path, map_location="cpu")
            incompat = self.pipe.dit.load_state_dict(state_dict, strict=False)
            print("[RESUME] missing keys:", len(incompat.missing_keys))
            print("[RESUME] unexpected keys:", len(incompat.unexpected_keys))

        # ==== 4) 先拿到 deno 和 ptc ====
        deno = self.pipe.denoising_model()
        ptc = deno.paired_track_conditioner


        # ==== 5) 重建 temporal_agg（关键步骤）====
        old_temporal = getattr(ptc, "temporal_agg", None)
        if old_temporal is not None and hasattr(old_temporal, "layers"):
            num_layers = len(old_temporal.layers)
        else:
            num_layers = 2  # 和你在 Paired3DTrackConditioner 里用的 temporal_layers=2 保持一致

        print(f"[INIT] Rebuild temporal_agg: d_model={ptc.dim}, heads={ptc.num_heads}, layers={num_layers}")

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=ptc.dim,
            nhead=ptc.num_heads,
            batch_first=True,
            norm_first=True,
        )
        new_temporal_agg = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        # 用 pipeline 的 dtype（一般是 bf16）
        new_temporal_agg = new_temporal_agg.to(dtype=self.pipe.torch_dtype)

        # 替换掉原来的 temporal_agg
        ptc.temporal_agg = new_temporal_agg

        # ==== 6) 对整个 Paired3DTrackConditioner 再 reset 一次参数 ====
        if hasattr(ptc, "reset_parameters"):
            with torch.no_grad():
                print("[INIT] reset Paired3DTrackConditioner (xyz/z/grid/sampling/splat/temporal_agg)")
                ptc.reset_parameters()

        # 打印一下 dim（只是信息，不参与逻辑）
        dim = self.pipe.dit.blocks[0].self_attn.q.weight.shape[0]
        print(f"[INFO] dim: {dim}")

        # ==== 7) 先整体 freeze，再精细打开 ====
        self.freeze_parameters()
        deno = self.pipe.denoising_model()
        ptc = self.pipe.dit.paired_track_conditioner

        # 7.1 主干里除了 paired_track_conditioner 以外的 self_attn 打开
        for name, param in deno.named_parameters():
            if "self_attn" in name and "paired_track_conditioner" not in name:
                param.requires_grad = True
        print_trainable_params(deno)
        # 7.2 控制 Paired3DTrackConditioner

        # 几何 proj 永远冻结
        # for m in [ptc.grid_proj, ptc.xyz_proj, ptc.z_proj]:
        #     for p in m.parameters():
        #         p.requires_grad_(False)

        # 三个 cross-attn：Q/K 冻结，只训 V + out
        def freeze_qk_keep_v_out(attn: nn.Module):
            for subname, subm in attn.named_children():
                if subname in ["to_q", "to_k"]:
                    for p in subm.parameters():
                        p.requires_grad_(False)
                elif subname in ["to_v", "to_out"]:
                    for p in subm.parameters():
                        p.requires_grad_(True)

        # 如果想训 sampling_attn，把下一行也打开
        # freeze_qk_keep_v_out(ptc.sampling_attn)
        # freeze_qk_keep_v_out(ptc.splat_src_attn)
        # freeze_qk_keep_v_out(ptc.splat_tgt_attn)

        for p in ptc.parameters():
            p.requires_grad_(True)
        print_trainable_params(ptc)

        # ==== 8) 打印一下 temporal_agg 的参数统计，确认已经正常 ====
        with torch.no_grad():
            print("[DEBUG] temporal_agg param stats AFTER rebuild & reset:")
            for n, p in ptc.temporal_agg.named_parameters():
                t = p.detach().float()
                print(n, p.shape, p.dtype, t.mean().item(), t.std().item())

        # ==== 9) 打印可训练参数量 ====
        trainable_params = 0
        seen_params = set()
        for _, module in self.pipe.denoising_model().named_modules():
            for param in module.parameters():
                if param.requires_grad and param not in seen_params:
                    trainable_params += param.numel()
                    seen_params.add(param)
        print(f"Total number of trainable parameters: {trainable_params}")

        # ==== 10) 训练相关配置 ====
        self.learning_rate = learning_rate
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload

    def freeze_parameters(self):
        self.pipe.requires_grad_(False)
        self.pipe.eval()
        self.pipe.denoising_model().train()


    def training_step(self, batch, batch_idx):
        latents = batch["latents"].to(self.device)
        prompt_emb = batch["prompt_emb"]
        prompt_emb["context"] = prompt_emb["context"][0].to(self.device)
        image_emb = batch["image_emb"]

        if "clip_feature" in image_emb:
            image_emb["clip_feature"] = image_emb["clip_feature"][0].to(self.device)
        if "y" in image_emb:
            image_emb["y"] = image_emb["y"][0].to(self.device)


        self.pipe.device = self.device
        noise = torch.randn_like(latents)
        timestep_id = torch.randint(0, self.pipe.scheduler.num_train_timesteps, (1,))
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(dtype=self.pipe.torch_dtype, device=self.pipe.device)

        extra_input = self.pipe.prepare_extra_input(
            latents,
            tracks_src=batch.get("tracks_src", None),
            tracks_tgt=batch.get("tracks_tgt", None),
            image_size=(args.height, args.width),   # (480,832)
        )

        origin_latents = copy.deepcopy(latents)
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timestep)
        tgt_latent_len = noisy_latents.shape[2] // 2
        noisy_latents[:, :, tgt_latent_len:, ...] = origin_latents[:, :, tgt_latent_len:, ...]
        training_target = self.pipe.scheduler.training_target(latents, noise, timestep)

        noise_pred = self.pipe.denoising_model()(
            noisy_latents, timestep=timestep, **prompt_emb, **extra_input, **image_emb,
            use_gradient_checkpointing=self.use_gradient_checkpointing,
            use_gradient_checkpointing_offload=self.use_gradient_checkpointing_offload
        )
        loss = torch.nn.functional.mse_loss(
            noise_pred[:, :, :tgt_latent_len, ...].float(),
            training_target[:, :, :tgt_latent_len, ...].float()
        )
        loss = loss * self.pipe.scheduler.training_weight(timestep)

        self.log("train_loss", loss, prog_bar=True)
        return loss


    def configure_optimizers(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.pipe.denoising_model().parameters())
        optimizer = torch.optim.AdamW(trainable_modules, lr=self.learning_rate)
        return optimizer


    def on_save_checkpoint(self, checkpoint):
        # 只在 rank0 保存，避免多卡同时写文件
        if not self.trainer.is_global_zero:
            return

        checkpoint_dir = self.trainer.checkpoint_callback.dirpath
        os.makedirs(checkpoint_dir, exist_ok=True)

        current_step = self.global_step
        print(f"Checkpoint directory: {checkpoint_dir}")
        print(f"Current step: {current_step}")

        checkpoint.clear()

        state_dict = self.pipe.denoising_model().state_dict()

        final_path = os.path.join(checkpoint_dir, f"step{current_step}.ckpt")
        tmp_path = final_path + f".tmp_pid{os.getpid()}"
        torch.save(state_dict, tmp_path)
        os.replace(tmp_path, final_path)   # 原子替换，避免半文件



def parse_args():
    parser = argparse.ArgumentParser(description="Train ReCamMaster")
    parser.add_argument("--task", type=str, default="data_process", required=True,
                        choices=["data_process", "train"], help="Task. `data_process` or `train`.")
    parser.add_argument("--dataset_path", type=str, default=None, required=True, help="The path of the Dataset.")
    parser.add_argument("--output_path", type=str, default="./", help="Path to save the model.")
    parser.add_argument("--text_encoder_path", type=str, default=None, help="Path of text encoder.")
    parser.add_argument("--image_encoder_path", type=str, default=None, help="Path of image encoder.")
    parser.add_argument("--vae_path", type=str, default=None, help="Path of VAE.")
    parser.add_argument("--dit_path", type=str, default=None, help="Path of DiT.")
    parser.add_argument("--tiled", default=False, action="store_true",
                        help="Whether enable tile encode in VAE. This option can reduce VRAM required.")
    parser.add_argument("--tile_size_height", type=int, default=34, help="Tile size (height) in VAE.")
    parser.add_argument("--tile_size_width", type=int, default=34, help="Tile size (width) in VAE.")
    parser.add_argument("--tile_stride_height", type=int, default=18, help="Tile stride (height) in VAE.")
    parser.add_argument("--tile_stride_width", type=int, default=16, help="Tile stride (width) in VAE.")
    parser.add_argument("--steps_per_epoch", type=int, default=500, help="Number of steps per epoch.")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames.")
    parser.add_argument("--height", type=int, default=480, help="Image height.")
    parser.add_argument("--width", type=int, default=832, help="Image width.")
    parser.add_argument("--dataloader_num_workers", type=int, default=4,
                        help="Number of subprocesses to use for data loading. 0 means main process.")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Learning rate.")
    parser.add_argument("--accumulate_grad_batches", type=int, default=1, help="The number of batches in gradient accumulation.")
    parser.add_argument("--max_epochs", type=int, default=1, help="Number of epochs.")
    parser.add_argument("--training_strategy", type=str, default="deepspeed_stage_1",
                        choices=["auto", "deepspeed_stage_1", "deepspeed_stage_2", "deepspeed_stage_3"],
                        help="Training strategy")
    parser.add_argument("--use_gradient_checkpointing", default=False, action="store_true",
                        help="Whether to use gradient checkpointing.")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true",
                        help="Whether to use gradient checkpointing offload.")
    parser.add_argument("--use_swanlab", default=False, action="store_true",
                        help="Whether to use SwanLab logger.")
    parser.add_argument("--swanlab_mode", default=None, help="SwanLab mode (cloud or local).")
    parser.add_argument("--metadata_file_name", type=str, default="metadata.csv")
    parser.add_argument("--resume_ckpt_path", type=str, default=None)
    args = parser.parse_args()
    return args


# =========================
# CHANGED (minimal but major speedup):
# - manual rank/world sharding
# - manual loop (no Lightning test)
# - tqdm progress bar
# =========================
@torch.inference_mode()
def data_process(args):
    rank, world = _get_rank_world()

    # Each SLURM task typically sees 1 GPU as cuda:0
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dataset = TextVideoDataset(
        args.dataset_path,
        os.path.join(args.dataset_path, args.metadata_file_name),
        max_num_frames=args.num_frames,
        frame_interval=1,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        is_i2v=args.image_encoder_path is not None
    )

    # Shard indices: rank r handles r, r+world, ...
    indices = list(range(rank, len(dataset), world))
    subset = torch.utils.data.Subset(dataset, indices)

    dataloader = torch.utils.data.DataLoader(
        subset,
        shuffle=False,
        batch_size=1,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
        persistent_workers=(args.dataloader_num_workers > 0),
        prefetch_factor=2 if args.dataloader_num_workers > 0 else None,
    )

    model = LightningModelForDataProcess(
        text_encoder_path=args.text_encoder_path,
        image_encoder_path=args.image_encoder_path,
        vae_path=args.vae_path,
        tiled=args.tiled,
        tile_size=(args.tile_size_height, args.tile_size_width),
        tile_stride=(args.tile_stride_height, args.tile_stride_width),
    ).to(device)
    model.eval()

    pbar = tqdm(
        total=len(subset),
        desc=f"rank {rank}/{world} VAE",
        dynamic_ncols=True,
        position=rank,          # 4 ranks -> 4 bars (in terminal); in log may interleave but still shows progress
        leave=True,
        mininterval=1.0
    )

    for batch_idx, batch in enumerate(dataloader):
        model.test_step(batch, batch_idx)
        pbar.update(1)

    pbar.close()


def train(args):
    dataset = ReCamMasterTrackTensorDataset(
        base_path=args.dataset_path,
        metadata_path=os.path.join(args.dataset_path, "metadata.csv"),
        steps_per_epoch=args.steps_per_epoch,
        train_h=args.height, train_w=args.width,
        # resize_side=832,
        npz_side=518,
        spatracker_folder="SpaTrackerV2",
        viz_enable=False,
        viz_dir="./viz_resize_832x480",
        viz_every_n=10,     # 每 10 次getitem保存一次
        viz_max_save=50,    # 最多保存 50 个样本        
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        batch_size=1,
        num_workers=args.dataloader_num_workers
    )
    model = LightningModelForTrain(
        dit_path=args.dit_path,
        learning_rate=args.learning_rate,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        resume_ckpt_path=args.resume_ckpt_path,
    )

    if args.use_swanlab:
        from swanlab.integration.pytorch_lightning import SwanLabLogger
        swanlab_config = {"UPPERFRAMEWORK": "DiffSynth-Studio"}
        swanlab_config.update(vars(args))
        swanlab_logger = SwanLabLogger(
            project="wan",
            name="wan",
            config=swanlab_config,
            mode=args.swanlab_mode,
            logdir=os.path.join(args.output_path, "swanlog"),
        )
        logger = [swanlab_logger]
    else:
        logger = None

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices="auto",
        precision="bf16",
        strategy=args.training_strategy,
        default_root_dir=args.output_path,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[pl.pytorch.callbacks.ModelCheckpoint(save_top_k=-1)],
        logger=logger,
    )
    trainer.fit(model, dataloader)


if __name__ == '__main__':
    pl.seed_everything(2025, workers=True)
    args = parse_args()
    os.makedirs(os.path.join(args.output_path, "checkpoints"), exist_ok=True)
    if args.task == "data_process":
        data_process(args)
    elif args.task == "train":
        train(args)
