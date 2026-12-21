import sys
import os
import argparse
import platform
import warnings
warnings.filterwarnings("ignore")

import onnxruntime as ort
import numpy as np
from PIL import Image, ImageOps
import cv2

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

def remove_bg(input_path, output_path, model_name="u2net.onnx", use_gpu=False, edge_shift=0, edge_feather=0, fill_holes=False):
    try:
        # 1. Hardware Providers
        available_providers = ort.get_available_providers()
        providers = []
        if use_gpu:
            preferred = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CoreMLExecutionProvider', 'ROCMExecutionProvider']
            for p in preferred:
                if p in available_providers:
                    providers.append(p)
        if 'CPUExecutionProvider' in available_providers:
            providers.append('CPUExecutionProvider')
        if not providers:
            providers = ['CPUExecutionProvider']

        # 2. Bulletproof Path Resolution
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(os.path.dirname(sys.executable))
            exe_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            exe_dir = base_dir

        # Check for RMBG-1.4 (SOTA 1024x1024 model)
        rmbg_file = os.path.join(base_dir, "rmbg-1.4.onnx")
        if not os.path.exists(rmbg_file):
            rmbg_file = os.path.join(exe_dir, "rmbg-1.4.onnx")

        # Upgrade default/u2net/isnet requests to RMBG-1.4 if available (handles both photos & 2D/anime cleanly)
        m_lower = model_name.lower()
        if ("u2net" in m_lower or "rmbg" in m_lower or "isnet" in m_lower) and os.path.exists(rmbg_file):
            model_path = rmbg_file
            is_rmbg = True
            is_isnet = False
        else:
            is_rmbg = False
            if os.path.isabs(model_name) and os.path.exists(model_name):
                model_path = model_name
            elif os.path.exists(os.path.join(os.getcwd(), model_name)):
                model_path = os.path.join(os.getcwd(), model_name)
            elif os.path.exists(os.path.join(base_dir, model_name)):
                model_path = os.path.join(base_dir, model_name)
            elif os.path.exists(os.path.join(exe_dir, model_name)):
                model_path = os.path.join(exe_dir, model_name)
            else:
                model_path = os.path.join(base_dir, model_name)

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Cannot find AI model at: {model_path} (checked cwd: {os.getcwd()})")

            is_isnet = "isnet" in os.path.basename(model_path).lower()

        # 3. Speed Optimization
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)

        # 4. Input Preprocessing (respect EXIF orientation and existing alpha)
        raw_img = Image.open(input_path)
        try:
            raw_img = ImageOps.exif_transpose(raw_img)
        except Exception:
            pass

        has_transparency = raw_img.mode in ("RGBA", "LA", "PA") or (raw_img.mode == "P" and "transparency" in raw_img.info)
        existing_alpha = None
        if has_transparency:
            raw_rgba = raw_img.convert("RGBA")
            alpha_arr = np.array(raw_rgba.getchannel("A"), dtype=np.float32) / 255.0
            if float(np.mean(alpha_arr < 0.98)) > 0.005:
                existing_alpha = alpha_arr
                # Composite transparent pixels over neutral gray for clean RMBG inference
                bg_canvas = Image.new("RGBA", raw_rgba.size, (128, 128, 128, 255))
                img = Image.alpha_composite(bg_canvas, raw_rgba).convert("RGB")
                rgb_orig = np.array(raw_rgba.convert("RGB")).astype(np.float32) / 255.0
            else:
                img = raw_rgba.convert("RGB")
                rgb_orig = np.array(img).astype(np.float32) / 255.0
        else:
            img = raw_img.convert("RGB")
            rgb_orig = np.array(img).astype(np.float32) / 255.0

        orig_w, orig_h = img.size

        pad_info = None
        if is_rmbg:
            # RMBG-1.4 Normalization: 1024x1024 stretched, (x - 0.5) / 1.0
            img_resized = img.resize((1024, 1024), Image.Resampling.BILINEAR)
            img_np = np.array(img_resized).astype(np.float32) / 255.0
            img_norm = (img_np - [0.5, 0.5, 0.5]) / [1.0, 1.0, 1.0]
        elif is_isnet:
            # ISNet-anime (skytnt/anime-seg): aspect-preserving centered letterbox pad to 1024x1024, RGB [0, 1]
            scale = 1024.0 / max(orig_w, orig_h)
            nw, nh = max(1, int(orig_w * scale)), max(1, int(orig_h * scale))
            ph, pw = 1024 - nh, 1024 - nw
            top, bottom = ph // 2, ph - (ph // 2)
            left, right = pw // 2, pw - (pw // 2)
            img_resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
            img_np = np.array(img_resized).astype(np.float32) / 255.0
            img_norm = np.pad(img_np, ((top, bottom), (left, right), (0, 0)), mode='constant', constant_values=0.0)
            pad_info = (top, 1024 - bottom, left, 1024 - right)
        else:
            # U2Net ImageNet Normalization
            img_resized = img.resize((320, 320), Image.Resampling.BILINEAR)
            img_np = np.array(img_resized).astype(np.float32) / 255.0
            img_norm = (img_np - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]

        img_data = np.transpose(img_norm, (2, 0, 1))
        img_data = np.expand_dims(img_data, axis=0).astype(np.float32)

        # 5. Run Model Inference
        inputs = {session.get_inputs()[0].name: img_data}
        ort_outs = session.run(None, inputs)
        raw_mask = ort_outs[0][0, 0, :, :]

        if pad_info is not None:
            top, bottom_end, left, right_end = pad_info
            raw_mask = raw_mask[top:bottom_end, left:right_end]

        # Only min-max normalize if raw output is outside calibrated [0, 1] sigmoid range
        m_min = float(np.min(raw_mask))
        m_max = float(np.max(raw_mask))
        if m_min < -1e-4 or m_max > 1.0 + 1e-4:
            if m_max > m_min:
                raw_mask = (raw_mask - m_min) / (m_max - m_min)
        raw_mask = np.clip(raw_mask, 0.0, 1.0)

        # 6. Smooth Upscaling to Native Image Resolution
        mask_full = cv2.resize(raw_mask, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        mask_full = np.clip(mask_full, 0.0, 1.0)

        # 6B. U2Net Saliency Consensus Gate (suppresses RMBG-1.4 border/background prop leaks)
        if is_rmbg:
            u2net_file = os.path.join(base_dir, "u2net.onnx")
            if not os.path.exists(u2net_file):
                u2net_file = os.path.join(exe_dir, "u2net.onnx")
            if os.path.exists(u2net_file):
                try:
                    u2_sess = ort.InferenceSession(u2net_file, sess_options=sess_options, providers=providers)
                    u2_img = np.array(img.resize((320, 320), Image.Resampling.BILINEAR)).astype(np.float32) / 255.0
                    u2_norm = (u2_img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
                    u2_in = np.expand_dims(np.transpose(u2_norm, (2, 0, 1)), axis=0).astype(np.float32)
                    u2_raw = np.clip(u2_sess.run(None, {u2_sess.get_inputs()[0].name: u2_in})[0][0, 0, :, :], 0.0, 1.0)
                    u2_full = np.clip(cv2.resize(u2_raw, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
                    if float(np.mean(u2_full > 0.15)) > 0.005:
                        r_px = max(2, int(min(orig_w, orig_h) * 0.004))
                        k_gate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_px * 2 + 1, r_px * 2 + 1))
                        u2_zone = cv2.dilate((u2_full > 0.15).astype(np.float32), k_gate)
                        u2_zone = cv2.GaussianBlur(u2_zone, (r_px * 2 + 1, r_px * 2 + 1), 0)
                        mask_full = mask_full * np.clip(u2_zone * 1.3, 0.0, 1.0)
                except Exception:
                    pass

        # 7. Background Screen Analysis (Strict Uniform Studio Green/Blue Screen Edge Despill)
        rgb = rgb_orig
        clean_rgb = rgb.copy()

        # Skip chroma-key heuristics when image already has an alpha cutout
        if existing_alpha is None and orig_w >= 8 and orig_h >= 8:
            border_px = max(4, min(orig_h, orig_w) // 50)
            c_tl = rgb[:border_px, :border_px].reshape(-1, 3)
            c_tr = rgb[:border_px, -border_px:].reshape(-1, 3)
            c_bl = rgb[-border_px:, :border_px].reshape(-1, 3)
            c_br = rgb[-border_px:, -border_px:].reshape(-1, 3)
            corners = np.concatenate([c_tl, c_tr, c_bl, c_br], axis=0)
            bg_median = np.median(corners, axis=0)
            corner_medians = np.stack([np.median(c, axis=0) for c in (c_tl, c_tr, c_bl, c_br)], axis=0)
            corner_spread = float(np.max(np.ptp(corner_medians, axis=0)))
            corner_std = float(np.max(np.std(corners, axis=0)))
            is_uniform_studio_bg = (corner_spread < 0.14) and (corner_std < 0.08)

            g_dom = bg_median[1] - max(bg_median[0], bg_median[2])
            b_dom = bg_median[2] - max(bg_median[0], bg_median[1])
            is_green = is_uniform_studio_bg and bool(bg_median[1] > 0.35 and g_dom > 0.22)
            is_blue = is_uniform_studio_bg and bool(bg_median[2] > 0.35 and b_dom > 0.22)

            # 8. Green / Blue Screen Despill & Soft-Fringe Cleanup (never alter solid foreground mask_full >= 0.75)
            key_channel = 1 if is_green else (2 if is_blue else None)
            if key_channel is not None:
                other_channels = [c for c in (0, 1, 2) if c != key_channel]
                c_a, c_b = rgb[:, :, other_channels[0]], rgb[:, :, other_channels[1]]
                c_key = rgb[:, :, key_channel]
                max_other = np.maximum(c_a, c_b)
                bg_dist = np.linalg.norm(rgb - bg_median[None, None, :], axis=2)

                spill = np.maximum(0.0, c_key - max_other)
                fringe_zone = (mask_full > 0.02) & (mask_full < 0.88) & (bg_dist < 0.25)
                clean_rgb[:, :, key_channel] = np.where(
                    (spill > 0) & fringe_zone,
                    np.minimum(c_key, 0.5 * c_a + 0.5 * c_b),
                    c_key
                )

                chroma_diff = c_key - max_other
                chroma_matte = 1.0 - np.clip((chroma_diff - 0.06) / 0.14, 0.0, 1.0)
                soft_bg_fringe = (mask_full < 0.75) & (bg_dist < 0.18)
                mask_full = np.where(soft_bg_fringe, np.minimum(mask_full, chroma_matte), mask_full)

        # Preserve any pre-existing transparency on RGBA/PNG inputs
        if existing_alpha is not None:
            mask_full = np.minimum(mask_full, existing_alpha)

        # 9. Optional Enclosed Hole Recovery (opt-in via --fill-holes for solid graphic icons)
        # Disabled by default so real cutouts keep transparent gaps (handles, rings, arms, letters)
        if fill_holes:
            mask_bin = (mask_full > 0.4).astype(np.uint8)
            contours, hierarchy = cv2.findContours(mask_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None:
                h_info = hierarchy[0]
                hole_mask = np.zeros_like(mask_bin)
                has_holes = False
                for i, c in enumerate(contours):
                    parent_idx = h_info[i][3]
                    if parent_idx != -1:
                        area = cv2.contourArea(c)
                        if area > 20:
                            cv2.drawContours(hole_mask, contours, i, 1, thickness=cv2.FILLED)
                            has_holes = True
                if has_holes:
                    mask_full = np.maximum(mask_full, hole_mask.astype(np.float32))

        # 10. Clean Faint Outer Haze / Backdrop Noise
        # Gently suppress tiny floating dust in background while protecting the subject
        mask_full = np.where(mask_full < 0.04, 0.0, mask_full)
        mask_full = np.where(mask_full > 0.96, 1.0, mask_full)

        alpha_u8 = (np.clip(mask_full, 0.0, 1.0) * 255).astype(np.uint8)

        # 11. Native Resolution Edge Shift & Feathering
        if edge_shift != 0:
            val = abs(edge_shift)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (val * 2 + 1, val * 2 + 1))
            if edge_shift > 0:
                alpha_u8 = cv2.dilate(alpha_u8, kernel, iterations=1)
            else:
                alpha_u8 = cv2.erode(alpha_u8, kernel, iterations=1)

        if edge_feather > 0:
            k_size = edge_feather * 2 + 1
            alpha_u8 = cv2.GaussianBlur(alpha_u8, (k_size, k_size), 0)

        # 12. Save Production Cutout
        clean_rgb_u8 = (clean_rgb * 255).astype(np.uint8)
        out_rgba = np.dstack([clean_rgb_u8, alpha_u8])
        out_img = Image.fromarray(out_rgba, mode="RGBA")
        out_img.save(output_path, "PNG")
        print("SUCCESS")

    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Asset Station AI Background Remover")
    parser.add_argument("input", help="Path to input image")
    parser.add_argument("output", help="Path to output image")
    parser.add_argument("--gpu", action="store_true", help="Enable GPU acceleration")
    parser.add_argument("--model", type=str, default="u2net.onnx", help="Model filename to use")
    parser.add_argument("--edge-shift", type=int, default=0, help="Erode (<0) or Dilate (>0) mask")
    parser.add_argument("--edge-feather", type=int, default=0, help="Gaussian blur feather amount")
    parser.add_argument("--fill-holes", action="store_true", help="Fill enclosed interior holes (for solid graphic icons)")

    args = parser.parse_args()

    remove_bg(args.input, args.output, args.model, args.gpu, args.edge_shift, args.edge_feather, args.fill_holes)