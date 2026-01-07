#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate metadata.csv for MultiCamVideo-Dataset using LLaVA-NeXT-Video (video captioning).
- One caption per scene (generated from one camera video, default cam01.mp4),
  then duplicated to cam01..cam10 entries for that scene.
- Output: <dataset_root>/metadata.csv with columns: file_name, text
- Progress bar (tqdm), resume, optional 4-bit loading.

Example:
  python gen_metadata_llava_next_video.py \
    --dataset_root /storage1/fs1/jacobsn/Active/user_f.qiao/datasets/4dvideo/MultiCamVideo-Dataset/MultiCamVideo-Dataset \
    --model_id llava-hf/LLaVA-NeXT-Video-7B-hf \
    --num_frames 32 \
    --max_new_tokens 64 \
    --load_in_4bit

Notes:
- By default we only scan split=train, because your TextVideoDataset joins base_path/train/<file_name>.
- The script writes metadata.csv incrementally (safe for long runs).
"""

import os
import re
import csv
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import numpy as np
from tqdm import tqdm

from transformers import (
    LlavaNextVideoForConditionalGeneration,
    LlavaNextVideoProcessor,
)

# Optional fallback decoder
try:
    import av  # PyAV
    _HAS_PYAV = True
except Exception:
    _HAS_PYAV = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", type=str, required=True,
                   help="Dataset root path that contains train/ and val/")

    p.add_argument("--split", type=str, default="train", choices=["train", "val"],
                   help="Which split folder to scan. Default: train")

    p.add_argument("--output_csv", type=str, default=None,
                   help="Where to write metadata.csv. Default: <dataset_root>/metadata.csv")

    p.add_argument("--model_id", type=str, default="llava-hf/LLaVA-NeXT-Video-7B-hf",
                   help="HF model id for LLaVA-NeXT-Video")

    p.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"],
                   help="Model dtype (float16 recommended).")

    p.add_argument("--load_in_4bit", action="store_true",
                   help="Load model in 4-bit via bitsandbytes (saves VRAM).")

    p.add_argument("--attn_impl", type=str, default=None, choices=[None, "flash_attention_2"],
                   help="Optional attention implementation (e.g., flash_attention_2).")

    p.add_argument("--num_frames", type=int, default=32,
                   help="How many frames to sample for captioning (32 is common).")

    p.add_argument("--max_new_tokens", type=int, default=64)

    p.add_argument("--prompt", type=str,
                   default="Write one concise sentence describing the main content of this video.",
                   help="Caption prompt")

    p.add_argument("--camera_for_caption", type=str, default="cam01.mp4",
                   help="Which camera video to use to generate the scene caption (default cam01.mp4).")

    p.add_argument("--duplicate_to_all_cams", action="store_true",
                   help="If set, write entries for all cams present in scene/videos/. "
                        "If not set, write only the camera_for_caption entry.")

    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing metadata.csv (otherwise resume/append).")

    # sharding (useful on clusters)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world_size", type=int, default=1)

    p.add_argument("--save_every", type=int, default=50,
                   help="Flush to disk every N scenes.")

    return p.parse_args()


def list_scene_video_dirs(dataset_root: str, split: str) -> List[Path]:
    """
    Return list of scene directories like:
      <root>/<split>/<f*_aperture*/sceneXXXX/videos>
    """
    root = Path(dataset_root) / split
    if not root.exists():
        raise FileNotFoundError(f"Split path not found: {root}")

    # Typical pattern: train/f18_aperture10/scene1/videos
    video_dirs = []
    for f_dir in sorted(root.iterdir()):
        if not f_dir.is_dir():
            continue
        # scene folders
        for scene_dir in sorted(f_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            if not re.match(r"scene\d+", scene_dir.name):
                continue
            vdir = scene_dir / "videos"
            if vdir.is_dir():
                video_dirs.append(vdir)
    return video_dirs


def shard_list(items: List[Path], rank: int, world_size: int) -> List[Path]:
    if world_size <= 1:
        return items
    return [x for i, x in enumerate(items) if (i % world_size) == rank]


def safe_relpath(path: Path, base: Path) -> str:
    # must be relative to <dataset_root>/<split>/ for your TextVideoDataset usage:
    # TextVideoDataset joins base_path/"train"/file_name
    rel = path.relative_to(base).as_posix()
    return rel


def extract_assistant_text(decoded: str) -> str:
    """
    decoded often looks like:
      "USER: ... ASSISTANT: <answer>"
    """
    # Most common:
    if "ASSISTANT:" in decoded:
        return decoded.split("ASSISTANT:")[-1].strip()
    # Fallback patterns
    m = re.search(r"(?:assistant|Assistant)\s*[:：]\s*(.*)$", decoded, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return decoded.strip()


def read_video_frames_pyav(video_path: str, num_frames: int) -> np.ndarray:
    """
    Decode full video with PyAV then uniformly sample num_frames.
    Return shape: (num_frames, H, W, 3) RGB uint8
    """
    if not _HAS_PYAV:
        raise RuntimeError("PyAV not installed, cannot fallback decode. Install av: pip install av")

    container = av.open(video_path)
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    container.close()

    if len(frames) == 0:
        raise RuntimeError(f"Decoded 0 frames: {video_path}")

    # Uniform sampling
    if len(frames) <= num_frames:
        idx = np.linspace(0, len(frames) - 1, len(frames)).astype(int)
    else:
        idx = np.linspace(0, len(frames) - 1, num_frames).astype(int)

    sampled = [frames[i] for i in idx]
    return np.stack(sampled, axis=0)


@torch.inference_mode()
def caption_one_video(
    model,
    processor,
    video_path: str,
    prompt: str,
    num_frames: int,
    max_new_tokens: int,
) -> str:
    """
    Try (A) processor.apply_chat_template with {"type":"video","path":...}
    If fails, fallback to (B) manual PyAV decode and processor(text=..., videos=...).
    """
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "video", "path": video_path},
            ],
        }
    ]

    inputs = None
    try:
        # transformers docs show this path-based usage
        inputs = processor.apply_chat_template(
            conversation,
            num_frames=num_frames,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        # move tensors
        for k, v in list(inputs.items()):
            if hasattr(v, "to"):
                inputs[k] = v.to(model.device)
    except Exception as e:
        # Fallback to manual decode (requires PyAV)
        clip = read_video_frames_pyav(video_path, num_frames=num_frames)
        text_prompt = f"USER: <video>\n{prompt}\nASSISTANT:"
        inputs = processor(text=text_prompt, videos=clip, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    decoded = processor.batch_decode(
        gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )[0]
    return extract_assistant_text(decoded)


def load_model_and_processor(model_id: str, dtype: str, load_in_4bit: bool, attn_impl: Optional[str]):
    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16

    kwargs = dict(
        torch_dtype=torch_dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    if load_in_4bit:
        # transformers docs mention quantization via bitsandbytes config; many installs also accept load_in_4bit directly
        kwargs["load_in_4bit"] = True

    if attn_impl is not None:
        kwargs["attn_implementation"] = attn_impl

    model = LlavaNextVideoForConditionalGeneration.from_pretrained(model_id, **kwargs)
    processor = LlavaNextVideoProcessor.from_pretrained(model_id)

    # Tip from HF docs: left padding can help batched generation accuracy
    try:
        processor.tokenizer.padding_side = "left"
    except Exception:
        pass

    model.eval()
    return model, processor


def read_existing_csv(csv_path: Path) -> Tuple[set, Dict[str, str]]:
    """
    Return:
      - existing_file_names set
      - scene_caption_cache: {scene_key: caption} if we can infer it
    """
    existing = set()
    scene_caption_cache = {}

    if not csv_path.exists():
        return existing, scene_caption_cache

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fn = row.get("file_name", "")
            txt = row.get("text", "")
            if fn:
                existing.add(fn)
                # scene key = everything up to ".../sceneXXXX"
                # file_name: fxx_apertureY/sceneZ/videos/camNN.mp4
                parts = fn.split("/")
                if len(parts) >= 2:
                    scene_key = "/".join(parts[:2])  # f*_aperture*/scene*
                    if scene_key not in scene_caption_cache and txt:
                        scene_caption_cache[scene_key] = txt
    return existing, scene_caption_cache


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    split_root = dataset_root / args.split
    if args.output_csv is None:
        output_csv = dataset_root / "metadata.csv"
    else:
        output_csv = Path(args.output_csv)

    # collect scene video dirs and shard
    all_video_dirs = list_scene_video_dirs(str(dataset_root), args.split)
    video_dirs = shard_list(all_video_dirs, args.rank, args.world_size)

    # resume logic
    existing_file_names, scene_caption_cache = (set(), {})
    if (not args.overwrite) and output_csv.exists():
        existing_file_names, scene_caption_cache = read_existing_csv(output_csv)

    # overwrite -> write header
    if args.overwrite and output_csv.exists():
        output_csv.unlink(missing_ok=True)

    # load model
    model, processor = load_model_and_processor(
        args.model_id, args.dtype, args.load_in_4bit, args.attn_impl
    )

    # open CSV in append mode and write header if needed
    need_header = not output_csv.exists()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    f_csv = output_csv.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f_csv, fieldnames=["file_name", "text"])
    if need_header:
        writer.writeheader()
        f_csv.flush()

    rows_buffer = []
    pbar = tqdm(video_dirs, desc=f"Captioning scenes (rank {args.rank}/{args.world_size})", dynamic_ncols=True)

    for vdir in pbar:
        # scene_key used for caching caption
        # vdir: <root>/<split>/<f...>/<scene...>/videos
        try:
            rel_scene = vdir.parent.relative_to(split_root).as_posix()  # f.../scene...
        except Exception:
            rel_scene = vdir.parent.name

        scene_key = rel_scene  # f.../scene...

        # If we already have a caption cached for this scene, reuse it
        caption = scene_caption_cache.get(scene_key, None)

        # choose which video to caption
        caption_video_path = vdir / args.camera_for_caption
        if not caption_video_path.exists():
            # fallback: pick first mp4 in videos/
            mp4s = sorted([p for p in vdir.iterdir() if p.suffix.lower() == ".mp4"])
            if len(mp4s) == 0:
                pbar.set_postfix({"skip": "no_mp4"})
                continue
            caption_video_path = mp4s[0]

        # generate caption if not cached
        if caption is None:
            try:
                caption = caption_one_video(
                    model=model,
                    processor=processor,
                    video_path=str(caption_video_path),
                    prompt=args.prompt,
                    num_frames=args.num_frames,
                    max_new_tokens=args.max_new_tokens,
                )
                scene_caption_cache[scene_key] = caption
            except Exception as e:
                pbar.set_postfix({"error": str(e)[:60]})
                continue

        # write entries
        if args.duplicate_to_all_cams:
            mp4s = sorted([p for p in vdir.iterdir() if p.suffix.lower() == ".mp4"])
        else:
            mp4s = [caption_video_path]

        wrote = 0
        for mp4 in mp4s:
            rel_file = safe_relpath(mp4, split_root)  # relative to <root>/<split>
            # IMPORTANT: your TextVideoDataset uses base_path/train/<file_name>
            # so file_name must be relative to the split folder (train/).
            if rel_file in existing_file_names:
                continue
            rows_buffer.append({"file_name": rel_file, "text": caption})
            existing_file_names.add(rel_file)
            wrote += 1

        pbar.set_postfix({"scene": scene_key, "wrote": wrote})

        # flush periodically
        if len(rows_buffer) >= args.save_every:
            for r in rows_buffer:
                writer.writerow(r)
            f_csv.flush()
            rows_buffer.clear()

    # final flush
    if rows_buffer:
        for r in rows_buffer:
            writer.writerow(r)
        f_csv.flush()
        rows_buffer.clear()

    f_csv.close()
    print(f"Done. Wrote metadata to: {output_csv}")


if __name__ == "__main__":
    main()
