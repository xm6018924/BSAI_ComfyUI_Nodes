import cv2
import os
import folder_paths
import torch
import numpy as np
import gc
import inspect
import re
from comfy.comfy_types import IO, ComfyNodeABC
from comfy_api.latest import InputImpl
import comfy.model_management as mm

try:
    from llama_cpp import Llama
except Exception:
    Llama = None

try:
    from llama_cpp.llama_chat_format import Qwen3VLChatHandler
except Exception:
    Qwen3VLChatHandler = None

try:
    from llama_cpp.llama_chat_format import Qwen35ChatHandler
except Exception:
    Qwen35ChatHandler = None

try:
    from llama_cpp.llama_chat_format import Qwen4ChatHandler
except Exception:
    Qwen4ChatHandler = None

try:
    from llama_cpp.llama_chat_format import Gemma4ChatHandler
except Exception:
    Gemma4ChatHandler = None

try:
    from llama_cpp.llama_chat_format import MTMDChatHandler
except Exception:
    MTMDChatHandler = None

import tempfile
import time
from pathlib import Path
from PIL import Image


def _bsai_qwen_build_handler(handler_cls, family, mmproj_path, think):
    """按家族参数构造 VL 视觉 handler；参数随 llama-cpp-python 版本不同，
    分三级降级尝试（专用参数 → 去 thinking/推理开关 → 最小 MTMD 参数）。全部失败返回 None。"""
    if handler_cls is None:
        return None
    base_kwargs = {"clip_model_path": mmproj_path, "verbose": False, "use_gpu": False}
    family_kwargs = {}
    if family in ("Qwen3.5-VL", "Qwen3.6-VL", "Qwen3.8-VL", "Qwen4-VL", "Gemma4"):
        family_kwargs["enable_thinking"] = think
    elif family == "Qwen3-VL":
        family_kwargs["force_reasoning"] = think
    # 第一级：家族参数 + 图像 token 约束
    try:
        return handler_cls(**base_kwargs, **family_kwargs, image_min_tokens=1024)
    except Exception:
        pass
    # 第二级：去掉家族专属开关，保留图像 token 约束
    try:
        return handler_cls(**base_kwargs, image_min_tokens=1024)
    except Exception:
        pass
    # 第三级：最小参数（MTMDChatHandler 等通用 handler 仅接受 clip/verbose/use_gpu）
    try:
        return handler_cls(**base_kwargs)
    except Exception:
        return None


if MTMDChatHandler is not None:
    class _BSAIQwen4MTMDHandler(MTMDChatHandler):
        """Qwen4（qwen4exp）模板适配层。

        Qwen4 的 GGUF 内置模板在 enable_thinking 未定义时默认 reasoning_effort='high'，
        即使节点里关掉 thinking 也会先生成一整段思考。通用 MTMDChatHandler 不会往模板里
        传 enable_thinking，所以这里在模板最前面显式 set 一次：关=off、开=high。
        只对带 Qwen4 标记的模板生效，其它模型原样透传。
        """

        def __init__(self, clip_model_path, verbose=False, use_gpu=False, enable_thinking=False):
            super().__init__(clip_model_path=clip_model_path, verbose=verbose, use_gpu=use_gpu)
            self._bsai_enable_thinking = bool(enable_thinking)

        def _get_chat_template(self, llama_model):
            tpl = super()._get_chat_template(llama_model)
            if "Qwen4 Jinja chat template" in tpl[:600] and "enable_thinking" in tpl:
                flag = "true" if self._bsai_enable_thinking else "false"
                return "{%% set enable_thinking = %s %%}" % flag + tpl
            return tpl
else:
    _BSAIQwen4MTMDHandler = None


def _bsai_qwen_build_qwen4_handler(mmproj_path, think):
    """Qwen4 视觉 handler：有专用 Qwen4ChatHandler 用专用，否则用带模板适配的 MTMD。"""
    if Qwen4ChatHandler is not None:
        h = _bsai_qwen_build_handler(Qwen4ChatHandler, "Qwen4-VL", mmproj_path, think)
        if h is not None:
            return h
    if _BSAIQwen4MTMDHandler is None:
        return None
    try:
        return _BSAIQwen4MTMDHandler(clip_model_path=mmproj_path, verbose=False,
                                      use_gpu=False, enable_thinking=bool(think))
    except TypeError:
        try:
            return _BSAIQwen4MTMDHandler(mmproj_path, False, False)
        except Exception:
            return None
    except Exception:
        return None


def _bsai_qwen_resolve_handler(family, mmproj_path, think):
    """专用 VL handler 优先；缺失时降级通用 MTMDChatHandler；再不行返回 None，由上层退纯文本。
    与 BSAI-MiniMAX-H3-Prompt / Prompt-Enhancer 的降级链保持一致。"""
    preferred = None
    if family == "Qwen4-VL":
        # Qwen4 GGUF（qwen4exp）视觉：专用 handler 优先，否则走带模板适配的通用 MTMD
        # （本机 0.3.38 的 mtmd 已实测可读 qwen4 mmproj）。
        handler = _bsai_qwen_build_qwen4_handler(mmproj_path, think)
        if handler is not None:
            return handler
        return _bsai_qwen_build_handler(MTMDChatHandler, family, mmproj_path, think)
    if family in ("Qwen3.5-VL", "Qwen3.6-VL", "Qwen3.8-VL"):
        preferred = Qwen35ChatHandler
    elif family == "Qwen3-VL":
        preferred = Qwen3VLChatHandler
    elif family == "Gemma4":
        preferred = Gemma4ChatHandler

    handler = _bsai_qwen_build_handler(preferred, family, mmproj_path, think)
    if handler is not None:
        return handler
    if preferred is not None:
        print("[BSAI QwenLoader] 当前 llama-cpp-python 不含该家族专用视觉 handler，"
              "已自动改用通用 MTMDChatHandler；若初始化仍失败将退纯文本模式。")
    return _bsai_qwen_build_handler(MTMDChatHandler, family, mmproj_path, think)


def _bsai_confine_comfy_path(path):
    """Return the realpath of path if it lies inside a ComfyUI input/output/temp dir, else None.

    The value is checked as text first: on Windows, resolving a network-share
    (UNC) path makes the machine connect to that host and authenticate with the
    signed-in account, so such values are refused before any realpath call.
    """
    raw = str(path or "").strip()
    if not raw:
        return None
    if raw[0:2] in ("\\\\", "//") or "://" in raw:
        return None
    if ".." in [p for p in raw.replace("\\", "/").split("/")]:
        return None
    bases_text = []
    for base in (folder_paths.get_input_directory(),
                 folder_paths.get_temp_directory(),
                 folder_paths.get_output_directory()):
        try:
            bases_text.append(os.path.normcase(os.path.normpath(base)))
        except Exception:
            continue
    if os.path.isabs(raw):
        norm = os.path.normcase(os.path.normpath(raw))
        if not any(norm == b or norm.startswith(b + os.sep) for b in bases_text):
            return None
    try:
        real = os.path.realpath(raw)
    except Exception:
        return None
    if not real:
        return None
    for base in (folder_paths.get_input_directory(),
                 folder_paths.get_temp_directory(),
                 folder_paths.get_output_directory()):
        try:
            base = os.path.realpath(base)
            if os.path.commonpath([base, real]) == base:
                return real
        except Exception:
            continue
    return None


class BSAI_MultiplePathsInputPlus:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "inputcount": ("INT", {"default": 1, "min": 1, "max": 1000, "step": 1}),
                "path_1": ("PATH",),
            },
            "optional": {
                "sample_fps": ("INT", {"default": 1, "min": 1, "max": 1000, "step": 1}),
                "max_frames": (
                    "INT",
                    {"default": 2, "min": 2, "max": (1 << 63) - 1, "step": 1},
                ),
                "use_total_frames": ("BOOLEAN", {"default": True}),
                "use_original_fps_as_sample_fps": ("BOOLEAN", {"default": True}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 100, "step": 1}),
            },
        }

    RETURN_TYPES = ("PATH",)
    RETURN_NAMES = ("paths",)
    FUNCTION = "combine_plus"
    CATEGORY = "BSAI"
    DESCRIPTION = """
Creates a path batch from multiple paths (BSAI Plus version).
Enhanced with batch processing support.
"""

    @staticmethod
    def convert_path_to_json(
        file_path,
        sample_fps=1,
        max_frames=1,
        use_total_frames=True,
        use_original_fps_as_sample_fps=True,
    ):
        ext = file_path.split(".")[-1].lower()

        if ext in ["jpg", "jpeg", "png", "bmp", "tiff", "webp"]:
            return {"type": "image", "image": f"{file_path}"}
        elif ext in ["mp4", "mkv", "mov", "avi", "flv", "wmv", "webm", "m4v"]:
            vidObj = cv2.VideoCapture(file_path)
            vr = []
            while vidObj.isOpened():
                ret, frame = vidObj.read()
                if not ret:
                    break
                else:
                    vr.append(frame)
            total_frames = len(vr) + 1
            avg_fps = vidObj.get(cv2.CAP_PROP_FPS)
            vidObj.release()
            return {
                "type": "video",
                "video": f"{file_path}",
                "fps": avg_fps if use_original_fps_as_sample_fps else sample_fps,
                "max_frames": total_frames if use_total_frames else max_frames,
            }
        else:
            return None

    def combine_plus(self, inputcount, **kwargs):
        path_list = []
        for c in range(inputcount):
            path = kwargs[f"path_{c + 1}"]

            filtered_kwargs = {
                k: v for k, v in kwargs.items() if not k.startswith("path_") and k != "batch_size"
            }

            # Confine user-supplied paths to ComfyUI's input/output/temp folders.
            path = _bsai_confine_comfy_path(path)
            if path is None:
                path_list.append(None)
                continue
            path = self.convert_path_to_json(path, **filtered_kwargs)
            path_list.append(path)
        return (path_list,)


class BSAI_VideoLoaderPlus(ComfyNodeABC):
    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [
            f
            for f in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, f))
        ]
        files = folder_paths.filter_files_content_types(files, ["video"])
        return {
            "required": {
                "file": (sorted(files), {"video_upload": True}),
                "frame_rate": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 120.0, "step": 1.0}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": (1 << 63) - 1, "step": 1}),
                "end_frame": ("INT", {"default": -1, "min": -1, "max": (1 << 63) - 1, "step": 1}),
            },
            "optional": {
                "loop": ("BOOLEAN", {"default": False}),
                "resize_width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
                "resize_height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 1}),
                "output_mode": (["full_video", "selected_frame"], {"default": "full_video"}),
                "frame_index": ("INT", {"default": 0, "min": 0, "max": 100000, "step": 1}),
            },
        }

    CATEGORY = "BSAI"

    RETURN_TYPES = (IO.VIDEO, IO.VIDEO, "IMAGE", "PATH", "INT", "INT", "IMAGE", "AUDIO")
    RETURN_NAMES = ("video", "single_frame", "single_frame_image", "path", "total_frames", "current_frame", "frames (H3 clip)", "audio (H3 clip)")
    FUNCTION = "load_video_plus"

    def _read_frame_at(self, video_path, target_frame):
        """精确读取指定帧号的帧。
        策略：先跳到目标帧前的关键帧附近，再逐帧 grab 到目标帧，确保帧号 100% 准确。
        返回 (frame_bgr, actual_frame_index)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target = max(0, min(int(target_frame), total - 1))

        # Seek close to the target frame (a bit earlier so we land before a keyframe)
        seek_target = max(0, target - 60)
        cap.set(cv2.CAP_PROP_POS_FRAMES, seek_target)

        # Actual position after set() (may be imprecise)
        actual_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        # Grab frames one by one until the target
        grabbed = 0
        while actual_pos < target:
            if not cap.grab():
                break
            actual_pos += 1
            grabbed += 1

        # Read the target frame
        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            # Fallback: read the first frame with a fresh capture
            cap2 = cv2.VideoCapture(video_path)
            ret2, frame2 = cap2.read()
            cap2.release()
            if not ret2:
                raise ValueError(f"Cannot read video frame (target frame {target})")
            return frame2, 0

        return frame, target

    def _get_silent_audio(self, video_path, frame_rate, duration_frames=1):
        """从源视频读取音频信息，生成对应时长的静音音频。
        如果源视频没有音频，返回 None。
        """
        import torch
        try:
            import av
            try:
                container = av.open(video_path)
            except Exception:
                return None

            audio_stream = None
            for stream in container.streams:
                if stream.type == "audio":
                    audio_stream = stream
                    break

            if audio_stream is None:
                container.close()
                return None

            sample_rate = audio_stream.sample_rate
            channels = audio_stream.channels
            layout_name = audio_stream.layout.name if audio_stream.layout else ("stereo" if channels >= 2 else "mono")
            container.close()

            # 生成静音音频
            duration_sec = duration_frames / frame_rate
            num_samples = int(sample_rate * duration_sec)
            if num_samples < 1:
                num_samples = 1

            waveform = torch.zeros(1, channels, num_samples, dtype=torch.float32)

            from comfy_api.latest import Types
            return Types.AudioComponents(
                waveform=waveform,
                sample_rate=sample_rate,
            )
        except Exception:
            return None

    def load_video_plus(self, file, frame_rate=30.0, start_frame=0, end_frame=-1, loop=False,
                        resize_width=0, resize_height=0, output_mode="full_video", frame_index=0):
        video_path = folder_paths.get_annotated_filepath(file)
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if actual_fps <= 0:
            actual_fps = frame_rate
        cap.release()
        
        if end_frame < 0 or end_frame > total_frames:
            end_frame = total_frames
        start_frame = max(0, min(start_frame, total_frames - 1))

        from comfy_api.latest import Types

        # ============================================================
        # 1号端口：video —— 永远输出完整视频（不受 start/end 影响）
        # ============================================================
        main_video = InputImpl.VideoFromFile(video_path)

        # ============================================================
        # 2号端口：single_frame —— 输出选中的单帧视频
        # ============================================================
        frame_bgr_single, single_idx = self._read_frame_at(video_path, frame_index)
        frame_rgb_single = cv2.cvtColor(frame_bgr_single, cv2.COLOR_BGR2RGB)
        if resize_width > 0 and resize_height > 0:
            frame_rgb_single = cv2.resize(frame_rgb_single, (resize_width, resize_height))
        frame_tensor_single = torch.from_numpy(frame_rgb_single).float() / 255.0
        frame_tensor_single = frame_tensor_single.unsqueeze(0)

        silent_audio_single = self._get_silent_audio(video_path, frame_rate, duration_frames=1)
        single_frame_video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=frame_tensor_single,
                frame_rate=frame_rate,
                audio=silent_audio_single,
            ),
            bit_depth=8,
            color_space="sRGB",
        )

        # ============================================================
        # 3号端口：single_frame_image —— 单帧图片
        # ============================================================
        single_image = frame_tensor_single.clone()

        # ============================================================
        # 7号端口：frames (H3视频帧) —— 只输出 start~end 区间的帧序列
        # ============================================================
        def read_clip_frames():
            """读取 start_frame 到 end_frame（含两端）的帧序列。
            使用精确定位策略：先 seek 到起始帧附近，再逐帧读取，确保帧号 100% 准确。
            """
            cap2 = cv2.VideoCapture(video_path)
            if not cap2.isOpened():
                raise ValueError(f"Cannot open video: {video_path}")

            total = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
            s = max(0, min(int(start_frame), total - 1))
            e = max(0, min(int(end_frame), total - 1))
            if e < s:
                e = s

            # 先粗跳到起始帧之前（往前多跳一些，确保落在关键帧之前）
            seek_target = max(0, s - 60)
            cap2.set(cv2.CAP_PROP_POS_FRAMES, seek_target)
            actual_pos = int(cap2.get(cv2.CAP_PROP_POS_FRAMES))

            # 逐帧 grab 到起始帧位置
            while actual_pos < s:
                if not cap2.grab():
                    break
                actual_pos += 1

            # 从起始帧读到结束帧（包含两端）
            frames_list = []
            current = actual_pos
            while current <= e:
                ret, frame = cap2.read()
                if not ret:
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if resize_width > 0 and resize_height > 0:
                    frame_rgb = cv2.resize(frame_rgb, (resize_width, resize_height))
                frames_list.append(frame_rgb)
                current += 1

            cap2.release()

            if len(frames_list) == 0:
                # 兜底：至少返回一帧
                fallback, _ = self._read_frame_at(video_path, s)
                fallback_rgb = cv2.cvtColor(fallback, cv2.COLOR_BGR2RGB)
                if resize_width > 0 and resize_height > 0:
                    fallback_rgb = cv2.resize(fallback_rgb, (resize_width, resize_height))
                frames_list.append(fallback_rgb)

            frames_np = np.stack(frames_list, axis=0)
            return torch.from_numpy(frames_np).float() / 255.0

        frames_out = read_clip_frames()

        # ============================================================
        # 8号端口：audio —— 只输出 start~end 区间的音频（含两端，与视频帧数对应）
        # ============================================================
        audio_out = None
        try:
            import av as _av
            container = _av.open(video_path)
            audio_stream = None
            for s in container.streams.audio:
                if s.codec_context is not None:
                    audio_stream = s
                    break
            if audio_stream is not None:
                resampler = _av.audio.resampler.AudioResampler(format='fltp', layout='stereo')
                audio_chunks = []
                for frame in container.decode(audio_stream):
                    resampled = resampler.resample(frame)
                    for rf in resampled:
                        arr = rf.to_ndarray()  # shape: (channels, samples) for fltp
                        audio_chunks.append(arr)
                container.close()
                if audio_chunks:
                    import numpy as _np
                    import torch as _torch
                    audio_data = _np.concatenate(audio_chunks, axis=-1)  # (channels, total_samples)
                    sample_rate = int(audio_stream.sample_rate)
                    waveform = _torch.from_numpy(audio_data).unsqueeze(0)  # (1, channels, total_samples)

                    total = int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FRAME_COUNT))
                    s = max(0, min(int(start_frame), total - 1))
                    e = max(0, min(int(end_frame), total - 1))
                    if e < s:
                        e = s

                    start_sec = s / actual_fps
                    end_sec = (e + 1) / actual_fps
                    start_sample = int(start_sec * sample_rate)
                    end_sample = int(end_sec * sample_rate)

                    if start_sample < waveform.shape[-1]:
                        end_sample = min(end_sample, waveform.shape[-1])
                        clipped = waveform[:, :, start_sample:end_sample]
                        audio_out = {"waveform": clipped, "sample_rate": sample_rate}
        except Exception as e:
            print(f"[BSAI VideoLoaderPlus] Audio extraction failed: {e}")
            audio_out = None

        return (main_video, single_frame_video, single_image, video_path, total_frames, single_idx, frames_out, audio_out)

    @classmethod
    def IS_CHANGED(cls, file, output_mode="full_video", frame_index=0, start_frame=0, end_frame=-1, **kwargs):
        video_path = folder_paths.get_annotated_filepath(file)
        mod_time = os.path.getmtime(video_path)
        return f"{mod_time}_{output_mode}_{frame_index}_{start_frame}_{end_frame}"

    @classmethod
    def VALIDATE_INPUTS(cls, file=None):
        # Only `file` is named here, so ComfyUI's built-in combo/min/max checks
        # keep running for every other input of this node (e.g. output_mode).
        # Adding **kwargs here would switch them off for the whole node.
        if file is None or not folder_paths.exists_annotated_filepath(file):
            return "Invalid video file: {}".format(file)
        return True


# Qwen Model Storage for BSAI nodes
class _BSAI_QwenStorage:
    model = None
    settings = None

    @classmethod
    def unload(cls):
        try:
            if cls.model and hasattr(cls.model, 'close'):
                cls.model.close()
        except Exception:
            pass
        cls.model = None
        cls.settings = None
        gc.collect()
        mm.soft_empty_cache()

    @classmethod
    def load(cls, config):
        if Llama is None:
            raise RuntimeError("llama-cpp-python (llama_cpp) is not installed. Please install it first.")

        if cls.model and cls.settings == config:
            return cls.model

        cls.unload()

        model_path = os.path.join(folder_paths.models_dir, "LLM", config["model"])
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        if _bsai_check_mtp_layer(model_path) and not _bsai_build_supports_nextn():
            no_mtp_path = _bsai_strip_mtp_layer(model_path)
            if no_mtp_path and os.path.exists(no_mtp_path):
                model_path = no_mtp_path

        mmproj = config.get("mmproj", "None")
        mmproj_path = None
        # "无" 为旧版哨兵标签：兼容老工作流 JSON 保存值
        if mmproj and mmproj not in ("None", "无"):
            mmproj_path = os.path.join(folder_paths.models_dir, "LLM", mmproj)
            if not os.path.exists(mmproj_path):
                raise FileNotFoundError(f"mmproj file not found: {mmproj_path}")

        family = config["family"]
        # 老工作流常把 Qwen4 文件挂在 Qwen3.8-VL 家族下：以 GGUF 真实架构为准自动纠正，
        # 这样不用改存档也能吃到 Qwen4 的模板（thinking off/on）适配。
        _arch = _bsai_gguf_architecture(model_path)
        if _arch == "qwen4exp" and family != "Qwen4-VL":
            print(f"[BSAI QwenLoader] 检测到 qwen4exp 架构，model_family 由 {family} 自动按 Qwen4-VL 处理。")
            family = "Qwen4-VL"
        think = config.get("think", False)
        n_ctx = int(config.get("n_ctx", 8192))
        n_gpu_layers = int(config.get("n_gpu_layers", -1))

        chat_handler = None
        if mmproj_path:
            chat_handler = _bsai_qwen_resolve_handler(family, mmproj_path, think)
            if chat_handler is None:
                # 专用与通用 MTMD handler 都不可用/初始化失败 → 放弃 mmproj 退纯文本，不再硬报错中断整图
                print("[BSAI QwenLoader] 视觉 handler 不可用，mmproj 不加载，降级为纯文本模式；"
                      "如需多模态请升级 llama-cpp-python 到支持 Qwen4/Qwen35/Qwen3VL/Gemma4 handler 的版本"
                      "（本机 0.3.38 自带通用 MTMD handler，Qwen4 mmproj 可正常使用）。")
                mmproj_path = None

        llama_kwargs = {
            "model_path": model_path,
            "chat_handler": chat_handler,
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "verbose": False,
        }

        try:
            cls.model = Llama(**llama_kwargs)
            cls.settings = dict(config)
            return cls.model
        except ValueError as e:
            if "Failed to load model from file" in str(e):
                mtp_detected = _bsai_check_mtp_layer(model_path)
                if mtp_detected:
                    no_mtp_path = _bsai_strip_mtp_layer(model_path)
                    if no_mtp_path:
                        llama_kwargs["model_path"] = no_mtp_path
                        try:
                            cls.model = Llama(**llama_kwargs)
                            cls.settings = dict(config)
                            cls.settings["model"] = os.path.basename(no_mtp_path)
                            return cls.model
                        except Exception:
                            pass
                    raise RuntimeError(
                        "Model load failed: this GGUF file contains an MTP/NextN prediction layer "
                        "(nextn_predict_layers), which the current llama-cpp-python build does not support.\n\n"
                        "Solutions:\n"
                        "1. An attempt was made to auto-generate an MTP-stripped version; check whether a -noMTP.gguf file exists next to the original.\n"
                        "2. Manually use an MTP-stripped GGUF file.\n"
                        "3. Or use a Qwen3.5/3.6 model without the MTP layer.\n"
                        f"Original error: {e}"
                    )
                raise RuntimeError(
                    "Model load failed: Failed to load model from file\n" +
                    "Possible causes:\n" +
                    "1. The model file is corrupted or the format is unsupported\n" +
                    "2. The installed llama-cpp-python version does not support this model architecture\n" +
                    "3. The model file path is wrong\n" +
                    "Suggestions:\n" +
                    "- Verify model file integrity\n" +
                    "- Update llama-cpp-python to the latest version\n" +
                    "- Make sure the model path is correct"
                )
            if "Failed to create context with model" in str(e):
                raise RuntimeError(
                    "Model load failed: Failed to create context with model\n" +
                    "Possible causes:\n" +
                    "1. The model file is corrupted or the format is unsupported\n" +
                    "2. The installed llama-cpp-python version does not support this model\n" +
                    "3. Insufficient VRAM\n" +
                    "4. The model file path is wrong\n" +
                    "Suggestions:\n" +
                    "- Verify model file integrity\n" +
                    "- Update llama-cpp-python to the latest version\n" +
                    "- Reduce GPU layers or use a smaller model\n" +
                    "- Make sure the model path is correct"
                )
            raise


def _bsai_list_llm_files():
    folder_name = "LLM"
    llm_dir = os.path.join(folder_paths.models_dir, folder_name)
    try:
        if folder_name not in folder_paths.folder_names_and_paths:
            folder_paths.folder_names_and_paths[folder_name] = ([llm_dir], {".gguf", ".safetensors", ".bin", ".pth", ".pt"})
    except Exception:
        pass
    try:
        return folder_paths.get_filename_list("LLM")
    except Exception:
        return []


def _bsai_ninfer_model_list():
    """NInfer 模型下拉：models/LLM 下所有 *.ninfer 相对路径。"""
    try:
        _m = _bsai_load_strata_manager()
        return [rel for rel, _abs in _m.NInferManager.list_models()]
    except Exception:
        return []


def _bsai_nemotron_model_list():
    """Nemotron 模型下拉：models/LLM/Nemotron 下所有非 mmproj 的 *.gguf。"""
    try:
        _m = _bsai_load_strata_manager()
        return [rel for rel, _abs, kind in _m.NemotronManager.list_models() if kind == "model"]
    except Exception:
        return []


def _bsai_flint_model_list():
    """Flint 模型下拉：models/LLM/flint 下所有非 mmproj 的 *.gguf。"""
    try:
        _m = _bsai_load_strata_manager()
        return [rel for rel, _abs in _m.FlintManager.list_models()]
    except Exception:
        return []


def _bsai_keep_or_auto(value, options, widget_name, auto_label="(Auto — first model found)"):
    """下拉值仍在列表里就原样返回；否则回退 Auto 并告警（不抛异常）。"""
    text = "" if value is None else str(value)
    if text.startswith("(Auto"):
        return text or auto_label
    if text in (options or []):
        return text
    # 旧工作流里的失效值：静默回退，不再每次执行都刷告警（排查时设 BSAI_DEBUG_WIDGET_WARN=1）
    if os.environ.get("BSAI_DEBUG_WIDGET_WARN", "") == "1":
        print(f"[BSAI] {widget_name}='{text}' 已不在可选列表，本次自动回退为 {auto_label}。")
    return auto_label


def _bsai_qwen4_model_list():
    """Qwen4 模型下拉：models/LLM 下所有 Qwen4 主模型（排除 mmproj 与 00002 分片）。"""
    try:
        _m = _bsai_load_strata_manager()
        return [rel for rel, _abs in _m.Qwen4Manager.list_models()]
    except Exception:
        return []


def _bsai_strata_q4_pack_list():
    """Qwen4 .strata 版下拉：models/LLM 下带 Qwen4-35B-A3B-{Tier}.strata 的目录。"""
    try:
        _m = _bsai_load_strata_manager()
        return [name for name, _dir in _m.StrataQ4Manager.list_packs()]
    except Exception:
        return []


def _bsai_basalt_pack_list():
    """Basalt 下拉：models/LLM 下所有 *.basalt（含子目录，rel 用 / 分隔）。"""
    try:
        _m = _bsai_load_strata_manager()
        return [rel for rel, _abs in _m.BasaltManager.list_packs()]
    except Exception:
        return []


def _bsai_deepseek_model_list():
    """DeepSeek-V4.1-Flash 模型下拉：models/LLM/DeepSeek 下已存在的 build
    (按 shard 文件名识别 IQ2_XXS / IQ2_XS / IQ1_M / UD-Q8_K_XL)。"""
    try:
        _m = _bsai_load_strata_manager()
        return list(_m.DeepSeekManager.list_builds())
    except Exception:
        return []


# DeepSeek-V4.1-Flash 系权重在 llama.cpp 进程内是不可推理的（2026-12-19 实测）：
#   deepseek41 = 6 分片主干，engram 表在与分片配套的独立文件里，缺片直接
#                "llama_model_loader: failed to load GGUF split"；
#   dflash     = DSpark 投机解码 draft 头，llama.cpp 要求 ctx_other（必须挂主模型
#                context），而 llama.py 的 draft_model 只是 token 预测 callable，
#                没有 ctx_other 入口 → "dflash requires ctx_other to be set"；
#   engram     = 记忆表，本身不是可推理模型。
# 这些文件一律转给 8083 的 strata-dsv41 引擎（pack + expert-profile 流式加载），
# 这样在 llama.cpp 下拉里选到它们也能正常出结果，而不是抛一句看不懂的 ValueError。
_BSAI_DEEPSEEK_GGUF_ARCHS = ("deepseek41", "dflash", "engram")


def _bsai_deepseek_build_for_file(model_file):
    """从所选 DeepSeek 权重路径推断 8083 引擎的 build 标签；推不出返回 None（=Auto）。

    1214 的权重都在 models/LLM/DeepSeek/dsv41-1214/ 下（路径带 1214）；
    1017 的是 ...-1017-....gguf 与 deepseek-v4.1-flash-shared/ 下的 engram / dspark。
    标签本身按 list_builds() 的现存量反推——1214 是否可见由 pack_ready 决定，
    pack 没打好时这里自然回落到 1017，交给引擎自己做默认选择。
    """
    text = str(model_file or "").replace("\\", "/").lower()
    try:
        builds = [str(b) for b in _bsai_deepseek_model_list()]
    except Exception:
        builds = []
    newer = [b for b in builds if "1214" in b.lower()]
    older = [b for b in builds if "1214" not in b.lower()]
    if "1214" in text:
        return newer[0] if newer else None
    if "1017" in text:
        return older[0] if older else None
    return newer[0] if newer else (older[0] if older else None)


def _bsai_load_strata_manager():
    """Load strata_manager.py ONCE per process and share it process-wide.

    背景: 此前各后端/加载器每次调用都用 importlib.util 重新加载
    strata_manager.py（从未缓存进 sys.modules），导致 FlintManager /
    NInferManager / NemotronManager 的类级状态（已启动的 llama-server
    进程 _proc、当前激活模型 _active_model_path）每次都重新变成空值。
    后果: ① 每次推理都误判"引擎未启动"，重复拉起新的 llama-server，
    多个实例在 Windows 上双绑定同一端口、请求随机卡死；
    ② 切换引擎时的自动卸载 (_bsai_stop_all_http_engines) 因 _proc 为空
    变成空操作，旧引擎不释放显存/内存。
    本函数优先复用 BSAI-LLM-Strata 插件启动时已导入的同名模块（真正的
    进程级单例），否则加载一次并注册到 sys.modules 缓存。
    """
    import sys as _sys
    import importlib.util as _ilu

    # 1) 复用 BSAI-LLM-Strata 插件启动时已导入的 strata_manager 实例
    #    (from .strata_manager import ... 注册为 <pkg>.strata_manager)
    for _name, _mod in list(_sys.modules.items()):
        _f = getattr(_mod, "__file__", "") or ""
        if _f.replace("\\", "/").endswith("BSAI-LLM-Strata/strata_manager.py"):
            _sys.modules["bsai_strata_manager"] = _mod
            return _mod

    # 2) 本文件已加载过的缓存
    _mod_name = "bsai_strata_manager"
    _m = _sys.modules.get(_mod_name)
    if _m is not None:
        return _m

    # 3) 首次加载：注册后再 exec，保证任何递归引用都拿到同一个实例
    _p = os.path.join(os.path.dirname(__file__), "..", "BSAI-LLM-Strata", "strata_manager.py")
    _spec = _ilu.spec_from_file_location(_mod_name, _p)
    _m = _ilu.module_from_spec(_spec)
    _sys.modules[_mod_name] = _m
    try:
        _spec.loader.exec_module(_m)
    except Exception:
        _sys.modules.pop(_mod_name, None)
        raise
    return _m


_BSAI_NEXTN_SUPPORT = None


def _bsai_build_supports_nextn():
    """当前 llama-cpp-python 的 llama.dll 是否认识 nextn/MTP 层（b12977+ 引擎）。

    0.3.36 时代的构建缺 llama.cpp 的 nextn 修复，必须把 MTP 层剥掉才能加载；
    0.3.38（本机 12-07 构建，qwen4exp/qwen3next 引擎）已能直接带 MTP 层加载，
    再剥一次只会白拷一份几十 GB 的 -noMTP.gguf。这里读一次 dll 里的符号判断，
    结果缓存；判断不出来时按旧行为（剥层）保守处理。
    """
    global _BSAI_NEXTN_SUPPORT
    if _BSAI_NEXTN_SUPPORT is not None:
        return _BSAI_NEXTN_SUPPORT
    ok = False
    try:
        import llama_cpp as _lc
        pkg = os.path.dirname(_lc.__file__)
        candidates = [
            os.path.join(pkg, "lib", "llama.dll"),
            os.path.join(os.path.dirname(pkg), "bin", "llama.dll"),
        ]
        for dll in candidates:
            if os.path.exists(dll):
                with open(dll, "rb") as f:
                    ok = b"nextn" in f.read()
                break
    except Exception:
        ok = False
    _BSAI_NEXTN_SUPPORT = ok
    if ok:
        print("[BSAI QwenLoader] 当前 llama.cpp 引擎支持 nextn/MTP 层，跳过 MTP 预剥离（不再生成 -noMTP 副本）。")
    return ok


_BSAI_ARCH_CACHE = {}


def _bsai_gguf_architecture(model_path):
    """读 GGUF 头里的 general.architecture（如 qwen4exp / qwen35moe），带缓存。

    用途：老工作流的 model_family 还写着 Qwen3.8-VL，但实际加载的是 Qwen4 文件时，
    自动按 Qwen4-VL 走，避免 thinking 开关失效、模板按 Qwen3 处理。
    """
    import struct as _struct
    try:
        st = os.stat(model_path)
        cache_key = (os.path.abspath(model_path), st.st_size, int(st.st_mtime))
    except Exception:
        return ""
    if cache_key in _BSAI_ARCH_CACHE:
        return _BSAI_ARCH_CACHE[cache_key]

    type_size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    arch = ""
    try:
        with open(model_path, "rb") as f:
            if _struct.unpack("<I", f.read(4))[0] != 0x46554747:
                return ""
            f.read(4)  # version
            f.read(8)  # tensor_count
            kv_count = _struct.unpack("<Q", f.read(8))[0]
            for _ in range(min(kv_count, 512)):
                klen = _struct.unpack("<Q", f.read(8))[0]
                key = f.read(klen).decode("utf-8", errors="replace")
                vtype = _struct.unpack("<I", f.read(4))[0]
                if key == "general.architecture" and vtype == 8:
                    slen = _struct.unpack("<Q", f.read(8))[0]
                    arch = f.read(slen).decode("utf-8", errors="replace")
                    break
                if vtype == 8:
                    f.seek(_struct.unpack("<Q", f.read(8))[0], 1)
                elif vtype == 9:
                    atype = _struct.unpack("<I", f.read(4))[0]
                    alen = _struct.unpack("<Q", f.read(8))[0]
                    if atype == 8:
                        for _ in range(alen):
                            f.seek(_struct.unpack("<Q", f.read(8))[0], 1)
                    else:
                        f.seek(type_size.get(atype, 1) * alen, 1)
                else:
                    f.seek(type_size.get(vtype, 1), 1)
    except Exception:
        arch = ""
    _BSAI_ARCH_CACHE[cache_key] = arch
    return arch


def _bsai_check_mtp_layer(model_path):
    """Check if a GGUF file contains MTP/NextN prediction layer metadata."""
    import struct as _struct
    try:
        with open(model_path, 'rb') as f:
            magic = _struct.unpack('<I', f.read(4))[0]
            if magic != 0x46554747:
                return False
            version = _struct.unpack('<I', f.read(4))[0]
            tensor_count = _struct.unpack('<Q', f.read(8))[0]
            kv_count = _struct.unpack('<Q', f.read(8))[0]

            for i in range(kv_count):
                key_len = _struct.unpack('<Q', f.read(8))[0]
                key = f.read(key_len).decode('utf-8', errors='replace')
                vtype = _struct.unpack('<I', f.read(4))[0]

                if 'nextn_predict' in key:
                    return True

                if vtype == 8:
                    str_len = _struct.unpack('<Q', f.read(8))[0]
                    f.read(str_len)
                elif vtype in (4, 5, 6):
                    f.read(4)
                elif vtype == 10:
                    f.read(8)
                elif vtype == 7:
                    f.read(1)
                elif vtype == 2:
                    f.read(1)
                elif vtype == 9:
                    array_type = _struct.unpack('<I', f.read(4))[0]
                    array_len = _struct.unpack('<Q', f.read(8))[0]
                    if array_type == 8:
                        for _ in range(array_len):
                            sl = _struct.unpack('<Q', f.read(8))[0]
                            f.read(sl)
                    elif array_type in (4, 5, 6):
                        f.read(4 * array_len)
                    elif array_type == 10:
                        f.read(8 * array_len)
                    elif array_type == 7:
                        f.read(array_len)
                    elif array_type == 2:
                        f.read(array_len)
                    else:
                        break
                else:
                    break
    except Exception:
        pass
    return False


def _bsai_strip_mtp_layer(model_path):
    """Strip MTP/NextN layer from GGUF file. Returns path to stripped file or None."""
    import struct as _struct
    try:
        from gguf.constants import GGML_QUANT_SIZES
    except Exception:
        return None

    base, ext = os.path.splitext(model_path)
    no_mtp_path = base + "-noMTP" + ext
    if os.path.exists(no_mtp_path):
        return no_mtp_path

    GGUF_MAGIC = 0x46554747
    ALIGNMENT = 32
    TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    try:
        with open(model_path, 'rb') as fin:
            magic = _struct.unpack('<I', fin.read(4))[0]
            version = _struct.unpack('<I', fin.read(4))[0]
            tensor_count = _struct.unpack('<Q', fin.read(8))[0]
            kv_count = _struct.unpack('<Q', fin.read(8))[0]

            metadata = []
            for i in range(kv_count):
                key_len = _struct.unpack('<Q', fin.read(8))[0]
                key = fin.read(key_len)
                vtype = _struct.unpack('<I', fin.read(4))[0]
                pos_before = fin.tell()
                _value = None
                if vtype == 8:
                    str_len = _struct.unpack('<Q', fin.read(8))[0]
                    fin.read(str_len)
                elif vtype in TYPE_SIZES:
                    fin.read(TYPE_SIZES[vtype])
                elif vtype == 9:
                    array_type = _struct.unpack('<I', fin.read(4))[0]
                    array_len = _struct.unpack('<Q', fin.read(8))[0]
                    if array_type == 8:
                        for _ in range(array_len):
                            sl = _struct.unpack('<Q', fin.read(8))[0]
                            fin.read(sl)
                    elif array_type in (4, 5, 6):
                        fin.read(4 * array_len)
                    elif array_type == 10:
                        fin.read(8 * array_len)
                    elif array_type == 7:
                        fin.read(array_len)
                    elif array_type == 2:
                        fin.read(array_len)
                pos_after = fin.tell()
                fin.seek(pos_before)
                raw_bytes = fin.read(pos_after - pos_before)
                metadata.append((key, vtype, raw_bytes))

            tensor_infos = []
            for i in range(tensor_count):
                name_len = _struct.unpack('<Q', fin.read(8))[0]
                name = fin.read(name_len)
                n_dims = _struct.unpack('<I', fin.read(4))[0]
                dims = [_struct.unpack('<Q', fin.read(8))[0] for _ in range(n_dims)]
                ttype = _struct.unpack('<I', fin.read(4))[0]
                offset = _struct.unpack('<Q', fin.read(8))[0]
                tensor_infos.append((name, n_dims, dims, ttype, offset))

            data_start = fin.tell()
            padded_data_start = (data_start + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

        new_metadata = []
        block_count_raw = None
        for key, vtype, raw_bytes in metadata:
            key_str = key.decode('utf-8', errors='replace')
            if 'nextn_predict' in key_str:
                continue
            if key_str.endswith('.block_count'):
                old_val = _struct.unpack('<I', raw_bytes[-4:])[0]
                new_raw = raw_bytes[:-4] + _struct.pack('<I', old_val - 1)
                new_metadata.append((key, vtype, new_raw))
            else:
                new_metadata.append((key, vtype, raw_bytes))

        new_tensor_infos = [t for t in tensor_infos if b'blk.64.' not in t[0]]

        with open(no_mtp_path, 'wb') as fout:
            fout.write(_struct.pack('<I', GGUF_MAGIC))
            fout.write(_struct.pack('<I', version))
            fout.write(_struct.pack('<Q', len(new_tensor_infos)))
            fout.write(_struct.pack('<Q', len(new_metadata)))

            for key, vtype, raw_bytes in new_metadata:
                fout.write(_struct.pack('<Q', len(key)))
                fout.write(key)
                fout.write(_struct.pack('<I', vtype))
                fout.write(raw_bytes)

            current_offset = 0
            offset_map = []
            for name, n_dims, dims, ttype, old_offset in new_tensor_infos:
                fout.write(_struct.pack('<Q', len(name)))
                fout.write(name)
                fout.write(_struct.pack('<I', n_dims))
                for d in dims:
                    fout.write(_struct.pack('<Q', d))
                fout.write(_struct.pack('<I', ttype))
                fout.write(_struct.pack('<Q', current_offset))

                if ttype in GGML_QUANT_SIZES:
                    block_size, type_size = GGML_QUANT_SIZES[ttype]
                    num_elems = 1
                    for d in dims:
                        num_elems *= d
                    tensor_size = (num_elems // block_size) * type_size
                else:
                    tensor_size = 0
                offset_map.append((old_offset, current_offset, tensor_size))
                current_offset += tensor_size
                current_offset = (current_offset + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT

            header_end = fout.tell()
            padded = (header_end + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
            fout.write(b'\x00' * (padded - header_end))

            with open(model_path, 'rb') as fin:
                for old_offset, new_offset, tensor_size in offset_map:
                    fin.seek(padded_data_start + old_offset)
                    data = fin.read(tensor_size)
                    fout.write(data)
                    padded_written = (len(data) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
                    if padded_written > len(data):
                        fout.write(b'\x00' * (padded_written - len(data)))

        return no_mtp_path
    except Exception:
        return None


def _bsai_call_chat_completion(llm, messages, params):
    kwargs = dict(params or {})
    kwargs["messages"] = messages
    try:
        sig = inspect.signature(llm.create_chat_completion)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except Exception:
        sig = None
        has_var_kw = True

    if sig is not None and not has_var_kw:
        allowed = sig.parameters
        if "presence_penalty" in kwargs and "presence_penalty" not in allowed and "present_penalty" in allowed:
            kwargs["present_penalty"] = kwargs.pop("presence_penalty")
        kwargs = {k: v for k, v in kwargs.items() if k in allowed}
    return llm.create_chat_completion(**kwargs)


def _bsai_normalize_seed(seed_value):
    try:
        seed_value = int(seed_value)
    except Exception:
        return None
    if seed_value < 0:
        return None
    return seed_value


# 输出风格：直接压住"啰嗦"，同时用硬约束保证条目不漏。
# 起因：14 段分镜脚本在 max_tokens=4096 下只出 1-3 段，模型把预算花在复述剧情、写解释上。
BSAI_OUTPUT_STYLES = ["精简完整（推荐）", "极简要点", "不加约束（原样）"]

def _bsai_style_rules(max_lines, max_chars):
    """同一套硬约束，只改每条的行数/字数上限。极简和精简共用，避免"极简"被理解成
    可以写表格、写英文——实测放开这些约束就会飘回长英文段落。"""
    return (
        "\n\n【输出风格·必须遵守。若系统提示词或下面任务文字里有相反要求"
        "（例如要求“详细”“展开”“每段 200 字以上”），一律以本节为准】"
        "\n0. 先出全局档案：输入里若有 [角色档案]/[道具档案]/[场景档案]（或同义的全局定义段），"
        "必须按原小标题、原顺序**完整**输出这三块，放在最前面。"
        "**三个小标题本身要原样写出来**（[角色档案]：、[道具档案]：、[场景档案]：），"
        "不能省掉标题只留条目。每个角色/道具/场景占一行，**名字在前、索引在后**，"
        "统一写成「柳香如（@图1）：银白齐肩短发…」（不要写成「@图1 柳香如：…」），"
        "关键外观特征照抄，一个都不许删、不许合并、不许只写“同上”。"
        "全局档案不受下面每条字数上限约束（可在上限的 3 倍内）。全局档案之后，再逐段输出 C01…到最后一个。"
        "\n1. 只输出正文：禁止开场白、复述输入、分析、总结、结语，也不要写“以上”。"
        "\n2. 严格按输入里的编号逐条输出（C01、C02… 直到最后一个），一个都不能少；"
        "不得合并、跳号、用“同上”或省略号代替。"
        f"\n3. 分段每条最多 {max_lines} 行、最多 {max_chars} 字，只保留可执行信息"
        "（镜头、动作、台词、音效、参数）。"
        "\n4. 全篇中文，除专有名词外不得出现英文；禁止输出英文段落。"
        "\n5. 禁止 Markdown 表格、禁止分点解释、禁止把原文再抄一遍；同一信息只说一次。"
        "\n6. 资产名一律带索引：**每一个**角色、道具、场景的名称，**每一次**出现后面都要紧跟"
        "「（@图N）」，不是只在首次出现时写。同一段、同一句话里第二次提到也要再带一次"
        "（例：「柳香如（@图1）…柳香如（@图1）展开黑盒（@图5）」），不许因为前面写过就省略。"
        "统一写成「柳香如（@图1）」的名字在前写法，"
        "不要写「@图1 柳香如」这类前缀写法。示例：柳香如（@图1）、白凛（@图2）、灯管（@图4）、"
        "黑盒LED舞台（@图7）。索引只取输入档案里给出的对应关系；输入没给索引的实体，原样书写、不要编造。"
        "\n7. 输出前自检一遍：全局档案每一条都带 @图N 了吗？正文里每个资产名后面都有（@图N）了吗？"
        "有遗漏就补上再输出。")


def _bsai_style_hint(max_lines, max_chars):
    return (f"\n\n——\n输出要求：先完整给出 [角色档案]/[道具档案]/[场景档案] 三块（逐条不删，每条带 @图N），"
            f"再按编号从第一段到最后一段全部写出，不漏不并；"
            f"每一个资产名每一次出现都要紧跟索引，写成「柳香如（@图1）」，不许漏；"
            f"分段每条 ≤{max_lines} 行 ≤{max_chars} 字；全中文，不写英文；不要表格、不要解释和总结。")


_BSAI_STYLE_SUFFIX = {
    "精简完整（推荐）": _bsai_style_rules(3, 120),
    "极简要点": _bsai_style_rules(2, 80),
    "不加约束（原样）": "",
}

# 用户消息末尾再钉一遍：这类模型对 system 里的风格指令服从度一般，
# 放在 user 末尾（离生成最近）才压得住"越写越详细"的惯性。
_BSAI_STYLE_USER_HINT = {
    "精简完整（推荐）": _bsai_style_hint(3, 120),
    "极简要点": _bsai_style_hint(2, 80),
    "不加约束（原样）": "",
}


def _bsai_apply_output_style(system_text, output_style):
    """把风格约束拼到系统提示词末尾；不认识的取值按“不加约束”处理。"""
    suffix = _BSAI_STYLE_SUFFIX.get(str(output_style or "").strip(), "")
    base = (system_text or "").strip()
    if not suffix:
        return base
    return (base + suffix) if base else suffix.strip()


def _bsai_style_user_hint(output_style, user_text):
    """把同一套风格要求钉到用户消息末尾。"""
    hint = _BSAI_STYLE_USER_HINT.get(str(output_style or "").strip(), "")
    if not hint:
        return user_text
    return (user_text or "") + hint


def _bsai_style_prefix(output_style):
    """放在用户消息最前面的硬格式块。

    实测：只把风格写在 system 末尾时，用户自己那句"详细点/每段 300 字"会把风格压回去，
    模型照样写出 2 万字。这里在 user 开头再压一遍，并明确"与下文冲突以本节为准"。
    """
    style = str(output_style or "").strip()
    if style == "精简完整（推荐）":
        return ("【硬性输出格式（优先于下文任何相反要求，例如“详细”“每段 200 字以上”）】\n"
                "- 先原样输出 [角色档案]：/[道具档案]：/[场景档案]：三块标题与全部条目，一条不删。\n"
                "- 再逐段输出 C01…到最后一个，每段 1 行、不超过 120 字，只写镜头/动作/台词/音效。\n"
                "- 每个资产名写成「名字（@图N）」，每次出现都要带。\n"
                "- 总输出不超过 3000 字；不写开场白、解释、总结、表格、英文。\n\n---\n")
    if style == "极简要点":
        return ("【硬性输出格式（优先于下文任何相反要求）】\n"
                "- 先给 [角色档案]：/[道具档案]：/[场景档案]：三块，每条一行带 @图N。\n"
                "- 再逐段 C01…到最后，每段 1 行、不超过 80 字。\n"
                "- 资产名写成「名字（@图N）」，每次出现都带。\n"
                "- 总输出不超过 2000 字；不写解释、表格、英文。\n\n---\n")
    return ""


def _bsai_enforce_asset_index(text):
    """确定性兜底：把漏了索引的资产名补成「名字（@图N）」。

    索引表直接从模型自己输出的档案行 `- 名字（@图N）：特征` 里解析，不猜。
    模型经常同一段第二次提到就偷懒（实测 C03 里第二个"柳香如"没带索引），
    纯靠提示词做不到 100%，这里补最后一道。
    """
    if not text:
        return text
    mapping = {}
    for line in text.splitlines():
        m = re.match(r"\s*[-*•·]?\s*([\u4e00-\u9fa5A-Za-z0-9]{1,12})（@图(\d+)）[：:]", line)
        if m:
            mapping.setdefault(m.group(1), m.group(2))
    if not mapping:
        return text

    names = sorted(mapping, key=len, reverse=True)
    out = text
    added = 0
    for name in names:
        idx = mapping[name]
        longer_rest = [n[len(name):] for n in names if n != name and n.startswith(name)]

        def _rep(m, name=name, idx=idx, longer_rest=longer_rest):
            nonlocal added
            start = m.start() + len(m.group(0)) - len(name)
            tail = out[start + len(name):]
            if tail.startswith("（@图") or tail.startswith("(@图"):
                return m.group(0)
            for rest in longer_rest:      # 当前其实是更长的资产名（如 黑盒LED舞台）
                if tail.startswith(rest):
                    return m.group(0)
            added += 1
            return m.group(0) + f"（@图{idx}）"

        out = re.sub(re.escape(name), _rep, out)
    if added:
        print(f"[BSAI] 资产索引兜底：补全 {added} 处漏写的（@图N）")
    return out


def _bsai_reset_llm_state(llm):
    try:
        ctx = getattr(llm, "_ctx", None)
        if ctx is not None and hasattr(ctx, "memory_clear"):
            ctx.memory_clear(True)
    except Exception:
        pass
    try:
        reset = getattr(llm, "reset", None)
        if callable(reset):
            reset()
        elif hasattr(llm, "n_tokens"):
            llm.n_tokens = 0
    except Exception:
        pass


# ---------------------------------------------------------------------------
# BSAI Strata HTTP backend: drop-in replacement for llama_cpp.Llama when the
# user runs Qwen3.8-Flash-Next via the Strata server at 127.0.0.1:8080.
# ---------------------------------------------------------------------------
class _BSAI_StrataHTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference:
    .create_chat_completion(messages=..., **params) and .n_ctx."""

    DEFAULT_BASE = "http://127.0.0.1:8080/v1"
    DEFAULT_MODEL = "qwen3.8-flash-next"

    def __init__(self, base_url=None, model=None, n_ctx=32768, quant_label=None):
        self.base_url = (base_url or self.DEFAULT_BASE).rstrip("/")
        self.model = model or self.DEFAULT_MODEL
        self.n_ctx = n_ctx
        self.quant_label = quant_label

    def create_chat_completion(self, messages=None, **kwargs):
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up
        import time as _time

        max_tokens_val = kwargs.get("max_tokens", 4096)

        payload = {
            "model": self.model,
            "messages": messages or [],
            "max_tokens": max_tokens_val,
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
            # 思考预算：给思考留一半，给回答留一半，避免思考用完所有 token
            "reasoning_budget_tokens": min(max_tokens_val // 2, 2048),
        }
        for k in ("frequency_penalty", "presence_penalty", "seed"):
            if k in kwargs and kwargs[k] is not None:
                payload[k] = kwargs[k]
        data = _json.dumps(payload).encode("utf-8")
        u = _up(self.base_url)

        def _try_connect():
            s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
            s.settimeout(600); s.setblocking(True)
            s.connect((u.hostname, u.port or 80))
            return s

        # First attempt
        try:
            s = _try_connect()
        except Exception as e:
            print(f"[BSAI] Strata connection failed, auto-starting service... ({e})")
            # Try to start Strata via the ComfyUI API
            started = False
            for port in [8188, 8191, 8000]:
                try:
                    import urllib.request as _urllib
                    url = f"http://127.0.0.1:{port}/bsai/strata/start"
                    req = _urllib.request.Request(url)
                    with _urllib.request.urlopen(req, timeout=5) as resp:
                        result = _json.loads(resp.read().decode())
                        if result.get("ok"):
                            print(f"[BSAI] Strata started successfully (pid={result.get('pid')})")
                            started = True
                            break
                except Exception:
                    continue

            if not started:
                raise ConnectionError(
                    f"Cannot connect to Strata service ({self.base_url}); auto-start also failed.\n"
                    "Please run START-HERE.bat to start the Strata service, then run the workflow."
                )

            # Wait for the service to become ready
            print("[BSAI] Waiting for Strata service to become ready...")
            for i in range(30):
                _time.sleep(2)
                try:
                    s = _try_connect()
                    print("[BSAI] Strata service is ready")
                    break
                except Exception:
                    if i == 29:
                        raise ConnectionError("Strata service startup timed out (60s); please check the logs.")
                    continue
            else:
                raise ConnectionError("Strata service startup timed out.")

        try:
            conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=600)
            conn.sock = s
            conn.request("POST", u.path + "/chat/completions", body=data,
                         headers={"Content-Type": "application/json", "Authorization": "Bearer strata"})
            return _json.loads(conn.getresponse().read().decode("utf-8", "replace"))
        finally:
            s.close()

    def close(self):
        pass


# BSAI NInfer HTTP backend: same Llama-mimicking interface, but talks to the
# local NInfer engine (AI蛮子 plugin) whose port is managed dynamically by
# NInferManager inside BSAI-LLM-Strata/strata_manager.py.
# ---------------------------------------------------------------------------
class _BSAI_NInferHTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference, routed to
    the local NInfer reverse engine (auto-started, dynamic port 808x)."""

    def __init__(self, n_ctx=32768, quant_label=None, ninfer_model="(Auto — first model found)"):
        self.n_ctx = n_ctx
        self.quant_label = quant_label
        self.ninfer_model = None if str(ninfer_model).startswith("(Auto") else str(ninfer_model)
        self._mgr = None

    def _manager(self):
        if self._mgr is None:
            self._mgr = _bsai_load_strata_manager().NInferManager
        return self._mgr

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running(model_path=self.ninfer_model)
        if not ok:
            raise ConnectionError(f"NInfer engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        max_tokens_val = kwargs.get("max_tokens", 4096)
        payload = {
            "messages": messages or [],
            "max_tokens": max_tokens_val,
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        mids = mgr.models()
        payload["model"] = mids[0] if mids else "default"
        data = _json.dumps(payload).encode("utf-8")
        u = _up(mgr.base_url())

        s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
        s.settimeout(600); s.setblocking(True)
        s.connect((u.hostname, u.port or 80))
        try:
            conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=600)
            conn.sock = s
            conn.request("POST", u.path + "/chat/completions", body=data,
                         headers={"Content-Type": "application/json"})
            return _json.loads(conn.getresponse().read().decode("utf-8", "replace"))
        finally:
            s.close()

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


# BSAI Flint HTTP backend: same Llama-mimicking interface, routed to the
# local Flint 40B engine (llama.cpp @127.0.0.1:8082), auto-started by
# FlintManager inside BSAI-LLM-Strata/strata_manager.py.
# ---------------------------------------------------------------------------
class _BSAI_FlintHTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference, routed to
    the local Flint 40B engine (llama.cpp, OpenAI-compatible @8082)."""

    def __init__(self, n_ctx=32768, quant_label=None, flint_model="(Auto — first model found)", enable_thinking=False):
        self.n_ctx = n_ctx
        self.quant_label = quant_label
        self.flint_model = None if str(flint_model).startswith("(Auto") else str(flint_model)
        self.enable_thinking = bool(enable_thinking)
        self._mgr = None

    def _manager(self):
        if self._mgr is None:
            self._mgr = _bsai_load_strata_manager().FlintManager
        return self._mgr

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running(model_path=self.flint_model)
        if not ok:
            raise ConnectionError(f"Flint engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        max_tokens_val = kwargs.get("max_tokens", 4096)
        payload = {
            "messages": messages or [],
            "max_tokens": max_tokens_val,
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        mids = mgr.models()
        payload["model"] = mids[0] if mids else "Flint-40B"
        if not self.enable_thinking:
            # Qwen3 系模板: 关闭思考, 否则思考可能耗尽整个 max_tokens,
            # 导致 content 为空(全部生成进入 reasoning_content)。
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        data = _json.dumps(payload).encode("utf-8")
        u = _up(mgr.base_url())

        s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
        s.settimeout(600); s.setblocking(True)
        s.connect((u.hostname, u.port or 80))
        try:
            conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=600)
            conn.sock = s
            conn.request("POST", u.path + "/chat/completions", body=data,
                         headers={"Content-Type": "application/json"})
            return _json.loads(conn.getresponse().read().decode("utf-8", "replace"))
        finally:
            s.close()

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


# BSAI Qwen4 HTTP backend: same Llama-mimicking interface, routed to the local
# Qwen4-35B-A3B engine (llama.cpp b12977+, OpenAI-compatible @8084, MTP on).
# Auto-started by Qwen4Manager inside BSAI-LLM-Strata/strata_manager.py.
# ---------------------------------------------------------------------------
class _BSAI_Qwen4HTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference, routed to
    the local Qwen4-35B-A3B engine (llama.cpp, OpenAI-compatible @8084)."""

    def __init__(self, n_ctx=32768, quant_label=None,
                 qwen4_model="(Auto — first model found)", enable_thinking=False):
        self.n_ctx = n_ctx
        self.quant_label = quant_label
        self.qwen4_model = None if str(qwen4_model).startswith("(Auto") else str(qwen4_model)
        self.enable_thinking = bool(enable_thinking)
        self._mgr = None

    def _manager(self):
        if self._mgr is None:
            self._mgr = _bsai_load_strata_manager().Qwen4Manager
        return self._mgr

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running(model_path=self.qwen4_model, n_ctx=self.n_ctx)
        if not ok:
            raise ConnectionError(f"Qwen4 engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        base_messages = list(messages or [])
        payload = {
            "messages": base_messages,
            "max_tokens": kwargs.get("max_tokens", 4096),
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        mids = mgr.models()
        payload["model"] = mids[0] if mids else "Qwen4-35B-A3B"
        if not self.enable_thinking:
            # Qwen4 模板支持 enable_thinking；关掉才会直接出正文，
            # 否则思考段可能吃满 max_tokens、content 为空。
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        u = _up(mgr.base_url())
        base_tokens = int(kwargs.get("max_tokens", 4096) or 0)

        def _post(body_payload):
            data = _json.dumps(body_payload).encode("utf-8")
            s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
            s.settimeout(900); s.setblocking(True)
            s.connect((u.hostname, u.port or 80))
            try:
                conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=900)
                conn.sock = s
                conn.request("POST", u.path + "/chat/completions", body=data,
                             headers={"Content-Type": "application/json"})
                return _json.loads(conn.getresponse().read().decode("utf-8", "replace"))
            finally:
                s.close()

        def _post_guarded(body_payload):
            """引擎被外部关掉/崩溃时，socket 会被对端 RST（WinError 10054）。
            这里先诊断+必要时重启，再重试一次，避免直接把 ConnectionResetError 抛给用户。"""
            last = None
            for attempt in (1, 2):
                try:
                    return _post(body_payload)
                except (_sk.error, ConnectionResetError, ConnectionAbortedError,
                        _hc.RemoteDisconnected) as e:
                    last = e
                    if isinstance(e, _sk.timeout):
                        raise
                    print(f"[BSAI] Qwen4 连接中断（{type(e).__name__}: {e}，第 {attempt} 次）")
                    if attempt == 2:
                        break
                    alive = False
                    try:
                        alive = bool(mgr.health(timeout=2.0).get("ok"))
                    except Exception:
                        alive = False
                    if not alive:
                        print("[BSAI] 引擎已不在（可能被关闭或崩溃），自动重启后重试…")
                        try:
                            mgr._proc = None
                            ok2, msg2 = mgr.ensure_running(model_path=self.qwen4_model, n_ctx=self.n_ctx)
                            print(f"[BSAI] 引擎重启: {ok2} {msg2}")
                            if not ok2:
                                break
                        except Exception as e2:
                            print(f"[BSAI] 引擎重启异常: {e2}")
                            break
                    else:
                        print("[BSAI] 引擎仍在运行，握手重试…")
                    time.sleep(1.5)
            raise RuntimeError(
                "Qwen4 引擎在生成过程中断开了连接（原始错误: %s）。\n"
                "常见原因：①引擎进程被别的脚本/窗口关掉 ②显存不足导致引擎崩溃 "
                "③同一台机器上有多个 ComfyUI 会话抢同一个 8084 引擎，其中一方退出时把它带走了。\n"
                "排查：看 custom_nodes/BSAI-LLM-Strata/qwen4-startup.log 末尾有没有 CUDA/OOM/abort；"
                "确认没有第二个进程在管 8084。" % last)

        resp = _post_guarded(payload)

        # 截断自动续写：llama-server 在 max_tokens 用完时只回 finish_reason=length，
        # 节点拿到的是半截正文，下游按段拆分就会静默少几段。这里带最多两次"接着写"
        # 的续写，把正文拼完整；仍不够再吼出来让人调 max_tokens。
        parts = []
        total_completion = 0
        rounds = 0
        while True:
            ch = (resp.get("choices") or [{}])[0]
            msgd = ch.get("message") or {}
            content = msgd.get("content") or ""
            parts.append(content)
            total_completion += int((resp.get("usage") or {}).get("completion_tokens") or 0)
            fr = ch.get("finish_reason")
            if fr != "length" or not content:
                break
            # 上下文余量不够就别续了，否则只会得到服务器错误
            spent = total_completion + int((resp.get("usage") or {}).get("prompt_tokens") or 0)
            if rounds >= 2 or spent > int(self.n_ctx or 32768) * 0.9:
                break
            rounds += 1
            print(f"[BSAI] Qwen4 输出到 max_tokens 上界，自动续写第 {rounds} 次 "
                  f"（已 {total_completion} token / {sum(len(p) for p in parts)} 字符）")
            payload["messages"] = base_messages + [
                {"role": "assistant", "content": "\n".join(parts)},
                {"role": "user", "content": "继续：紧接上面被打断的地方往下写，不要重复已写内容，"
                                            "不要写解释或总结，直接续正文。"},
            ]
            payload["max_tokens"] = base_tokens
            resp = _post_guarded(payload)

        if rounds:
            merged = "\n".join([p for p in parts if p])
            ch = (resp.get("choices") or [{}])[0]
            ch["message"] = dict(ch.get("message") or {}, content=merged)
            ch["finish_reason"] = ch.get("finish_reason") or "stop"
            resp["choices"] = [ch] + (resp.get("choices") or [])[1:]
            resp["usage"] = dict(resp.get("usage") or {}, completion_tokens=total_completion)

        try:
            ch = (resp.get("choices") or [{}])[0]
            if ch.get("finish_reason") == "length":
                body_len = len((ch.get("message") or {}).get("content") or "")
                print(f"[BSAI] 警告: Qwen4 续写后仍被截断（共 {total_completion} token，正文 {body_len} 字符）。"
                      "请提高本节点 max_tokens/context_length，或把 output_style 调成「精简完整」。")
        except Exception:
            pass
        return resp

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


# BSAI Strata-Qwen4 HTTP backend: the .strata 版（Compact/Balanced/Ultra +
# strata-q4-lite），由 Strata Control 的 serve/server.py 在 127.0.0.1:8086 上服务。
# 和 8084 的 GGUF + llama.cpp 是两条独立链路，可同时存在（显存够的话）。
# 目前引擎还不读图片（--features 没有 vision=1），所以遇到 image_url 会
# 剥掉图片、保留文字，并打一行日志，避免整个节点因为 400 直接失败。
# ---------------------------------------------------------------------------
def _bsai_basalt_vision_mode(value=None):
    """Basalt 视觉模式：默认 dynamic（编码器按请求借 expert cache，静止不占显存）。
    想关掉设 BSAI_BASALT_VISION=off；也可给 cpu 或 GPU 序号。"""
    if value is None or value is False or value == "":
        value = os.environ.get("BSAI_BASALT_VISION", "dynamic")
    if value is True:
        return "dynamic"
    s = str(value).strip()
    return s or "dynamic"


def _bsai_messages_have_images(messages):
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
                    return True
    return False


class _BSAI_BasaltHTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference, routed to
    the local Basalt engine (Blackwell sm_120, own .basalt packs, @8087)."""

    def __init__(self, n_ctx=16384, pack=None, kv="Auto", vision="dynamic",
                 enable_thinking=False):
        self.n_ctx = n_ctx
        self.pack = pack
        self.kv = kv or "Auto"
        # 传 True/False 也行：True -> dynamic，False -> off
        self.vision = "off" if vision is False else _bsai_basalt_vision_mode(vision)
        self.enable_thinking = bool(enable_thinking)
        self._mgr = None

    def _manager(self):
        if self._mgr is None:
            self._mgr = _bsai_load_strata_manager().BasaltManager
        return self._mgr

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running(model_label=self.pack, ctx=self.n_ctx,
                                     kv=self.kv, vision=self.vision)
        if not ok:
            raise ConnectionError(f"Basalt engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        payload = {
            "messages": list(messages or []),
            "max_tokens": kwargs.get("max_tokens", 4096),
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        if kwargs.get("top_k"):
            payload["top_k"] = kwargs.get("top_k")
        mids = mgr.models()
        payload["model"] = mids[0] if mids else "basalt-local"
        if not self.enable_thinking:
            payload["reasoning_effort"] = "none"

        u = _up(mgr.base_url())

        def _post(body_payload):
            data = _json.dumps(body_payload).encode("utf-8")
            s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
            s.settimeout(1800)
            s.setblocking(True)
            s.connect((u.hostname, u.port or 80))
            try:
                conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=1800)
                conn.sock = s
                conn.request("POST", u.path + "/chat/completions", body=data,
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", "replace")
                if resp.status >= 400:
                    raise RuntimeError(f"Basalt HTTP {resp.status}: {raw[:300]}")
                return _json.loads(raw)
            finally:
                s.close()

        try:
            return _post(payload)
        except RuntimeError as e:
            if "reasoning_effort" in str(e) and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                print("[BSAI] Basalt：服务端不认 reasoning_effort，去掉该参数重试")
                return _post(payload)
            # 引擎是文本模式起的（images=off），这条请求带图：切到 dynamic 重起一次再发
            if "without image input" in str(e) and _bsai_messages_have_images(payload.get("messages")):
                if str(self.vision).lower() in ("off", "0", "false", "none", ""):
                    self.vision = "dynamic"
                print(f"[BSAI] Basalt：引擎未开视觉，按 vision={self.vision} 重启后重试")
                ok, msg = mgr.ensure_running(model_label=self.pack, ctx=self.n_ctx,
                                             kv=self.kv, vision=self.vision)
                if not ok:
                    raise ConnectionError(f"Basalt engine failed to start: {msg}")
                return _post(payload)
            # KV 池装不下整段上下文（权重/ComfyUI 先占走了显存，池子只剩几百 MiB）：
            # 逐级减半上下文重启，直到池子装得下；成功一次就把新上下文记住，别反复重启。
            low = str(e).lower()
            # 物理内存不够装权重（引擎原文：RAM ran out loading）：降 ctx 没用，直接给结论
            if "ram ran out" in low or "ran out loading" in low:
                raise ConnectionError(
                    "Basalt 装模型时物理内存不够了（引擎报 RAM ran out loading）。"
                    "这台机器只有 63.5 GB，先停掉/卸载正在跑的视频渲染（或别的 LLM 引擎）再重试；"
                    "或者换更小的 .basalt 包。") from e
            if ("do not hold one conversation" in low or "kv pool" in low
                    or "cells need" in low or "--max-context" in low):
                ctx_try = int(self.n_ctx or 16384)
                while ctx_try > 4096:
                    ctx_try = max(4096, ctx_try // 2)
                    print(f"[BSAI] Basalt：KV 池装不下 {self.n_ctx} 上下文，降到 {ctx_try} 重启重试")
                    ok, msg = mgr.ensure_running(model_label=self.pack, ctx=ctx_try,
                                                 kv=self.kv, vision=self.vision)
                    if not ok:
                        raise ConnectionError(f"Basalt engine failed to start: {msg}")
                    try:
                        out = _post(payload)
                    except RuntimeError as e2:
                        low2 = str(e2).lower()
                        if ("do not hold one conversation" in low2 or "cells need" in low2
                                or "--max-context" in low2 or "kv pool" in low2):
                            continue
                        raise
                    self.n_ctx = ctx_try
                    return out
                raise
            raise

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


class _BSAI_StrataQ4HTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference, routed to
    the local Qwen4-35B-A3B .strata engine (Strata Control, @8086)."""

    def __init__(self, n_ctx=32768, pack=None, tier="Auto", ple="Auto",
                 use_mtp=True, enable_thinking=False):
        self.n_ctx = n_ctx
        self.pack = pack
        self.tier = tier or "Auto"
        self.ple = ple or "Auto"
        self.use_mtp = bool(use_mtp)
        self.enable_thinking = bool(enable_thinking)
        self._mgr = None
        self._warned_images = False

    def _manager(self):
        if self._mgr is None:
            self._mgr = _bsai_load_strata_manager().StrataQ4Manager
        return self._mgr

    @staticmethod
    def _strip_images(messages):
        """把 OpenAI 多模态 content 里的图片项去掉，返回 (纯文本 messages, 去掉了几个)。"""
        drop = 0
        out = []
        for m in messages or []:
            content = (m or {}).get("content")
            if isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
                        drop += 1
                        continue
                    parts.append(p)
                m = dict(m)
                if len(parts) == 1 and parts[0].get("type") == "text":
                    m["content"] = parts[0].get("text", "")
                else:
                    m["content"] = parts
            out.append(m)
        return out, drop

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running(model_label=self.pack, tier=self.tier, ple=self.ple,
                                     ctx=self.n_ctx, use_mtp=self.use_mtp)
        if not ok:
            raise ConnectionError(f"Qwen4 Strata engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        # 0.1.75+ 的 strata-q4-lite 已原生支持视觉（管理器启动时带 --vision/--parallel 1），
        # 图片必须原样透传；只有引擎明确报「with image input」不支持时才降级成纯文本。
        base_messages = list(messages or [])
        text_only_messages, dropped = self._strip_images(list(messages or []))

        payload = {
            "messages": base_messages,
            "max_tokens": kwargs.get("max_tokens", 4096),
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        if kwargs.get("top_k"):
            payload["top_k"] = kwargs.get("top_k")
        mids = mgr.models()
        payload["model"] = mids[0] if mids else "qwen4-35b-a3b-balanced"
        if not self.enable_thinking:
            payload["reasoning_effort"] = "none"

        u = _up(mgr.base_url())

        def _post(body_payload):
            data = _json.dumps(body_payload).encode("utf-8")
            s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
            s.settimeout(1800); s.setblocking(True)
            s.connect((u.hostname, u.port or 80))
            try:
                conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=1800)
                conn.sock = s
                conn.request("POST", u.path + "/chat/completions", body=data,
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", "replace")
                if resp.status >= 400:
                    raise RuntimeError(f"Qwen4-Strata HTTP {resp.status}: {raw[:300]}")
                return _json.loads(raw)
            finally:
                s.close()

        try:
            return _post(payload)
        except RuntimeError as e:
            # 老 Control 不认 reasoning_effort：去掉再来一次
            if "reasoning_effort" in str(e) and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                print("[BSAI] Qwen4 Strata：Control 不认 reasoning_effort，去掉该参数重试")
                return _post(payload)
            # 引擎没开视觉（缺 Vision.strata / 旧引擎）时，退回纯文本并只提示一次
            low = str(e).lower()
            if dropped and ("without image input" in low or "vision" in low or "image" in low):
                if not self._warned_images:
                    self._warned_images = True
                    print(f"[BSAI] Qwen4 Strata：引擎拒绝图片输入，已去掉 {dropped} 张图、仅用文字继续。"
                          f"请确认 models/LLM/Qwen4-35B-A3B-Strata 下有 Qwen4-35B-A3B-Vision.strata 且引擎≥0.1.75。")
                payload["messages"] = text_only_messages
                return _post(payload)
            raise

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


# BSAI DeepSeek HTTP backend: same Llama-mimicking interface, routed to the
# local DeepSeek-V4.1-Flash engine (Strata strata-dsv41 @127.0.0.1:8083),
# auto-started by DeepSeekManager inside BSAI-LLM-Strata/strata_manager.py.
# ---------------------------------------------------------------------------
class _BSAI_DeepSeekHTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference, routed to
    the local DeepSeek-V4.1-Flash engine (Strata, OpenAI-compatible @8083)."""

    def __init__(self, n_ctx=32768, quant_label=None, deepseek_build=None, enable_thinking=False):
        self.n_ctx = n_ctx
        self.quant_label = quant_label
        self.deepseek_build = deepseek_build
        self.enable_thinking = bool(enable_thinking)
        self._mgr = None

    def _manager(self):
        # BSAI 2026-11-01: 走 _bsai_load_strata_manager() 的进程级单例, 与
        # _bsai_stop_all_http_engines / ModelLoader 共用同一个模块实例。
        # 之前这里各自 exec_module 会得到独立副本, DeepSeekManager._proc /
        # _active_build 与别处看到的不一致; 配合 ensure_running 的 health
        # 短路虽已不会误杀引擎, 但状态不通仍会导致重复拉起。
        if self._mgr is None:
            self._mgr = _bsai_load_strata_manager().DeepSeekManager
        return self._mgr

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running(model_build=self.deepseek_build)
        if not ok:
            raise ConnectionError(f"DeepSeek engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        max_tokens_val = kwargs.get("max_tokens", 8192)
        payload = {
            "messages": messages or [],
            "max_tokens": max_tokens_val,
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        mids = mgr.models()
        payload["model"] = mids[0] if mids else "deepseek-v4.1-flash"
        if not self.enable_thinking:
            # DeepSeek-V4.1: 通过 reasoning_effort 控制思考强度。
            # enable_thinking=False 时设为 low, 避免思考耗尽 max_tokens。
            payload["reasoning_effort"] = "low"
        data = _json.dumps(payload).encode("utf-8")
        u = _up(mgr.base_url())

        s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
        s.settimeout(600); s.setblocking(True)
        s.connect((u.hostname, u.port or 80))
        try:
            conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=600)
            conn.sock = s
            conn.request("POST", u.path + "/chat/completions", body=data,
                         headers={"Content-Type": "application/json"})
            return _json.loads(conn.getresponse().read().decode("utf-8", "replace"))
        finally:
            s.close()

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


# BSAI Glimmer HTTP backend: same Llama-mimicking interface, routed to the
# local Meta Muse-Glimmer 1.5 30B engine (Strata strata-glimmer @127.0.0.1:8089),
# auto-started by GlimmerManager inside BSAI-LLM-Strata/strata_manager.py.
# ---------------------------------------------------------------------------
class _BSAI_GlimmerHTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference, routed to
    the local Muse-Glimmer 1.5 30B engine (Strata, OpenAI-compatible @8089).

    tier="glimmer" 是标准 Meta 对齐档；tier="glimmer-nsfw" 是最开放版
    （CHiPS-Abliterated）——同一颗引擎同一端口，由 GlimmerManager 互斥切换。
    """

    def __init__(self, n_ctx=32768, enable_thinking=False, tier="glimmer"):
        self.n_ctx = n_ctx
        self.enable_thinking = bool(enable_thinking)
        self.tier = tier or "glimmer"
        self._mgr = None

    def _manager(self):
        if self._mgr is None:
            self._mgr = _bsai_load_strata_manager().GlimmerManager
        return self._mgr

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running(tier=self.tier)
        if not ok:
            raise ConnectionError(f"Glimmer engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        max_tokens_val = kwargs.get("max_tokens", 8192)
        payload = {
            "messages": messages or [],
            "max_tokens": max_tokens_val,
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        mids = mgr.models()
        payload["model"] = mids[0] if mids else "muse-glimmer"
        data = _json.dumps(payload).encode("utf-8")
        u = _up(mgr.base_url())

        s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
        s.settimeout(600); s.setblocking(True)
        s.connect((u.hostname, u.port or 80))
        try:
            conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=600)
            conn.sock = s
            conn.request("POST", u.path + "/chat/completions", body=data,
                         headers={"Content-Type": "application/json"})
            return _json.loads(conn.getresponse().read().decode("utf-8", "replace"))
        finally:
            s.close()

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


# BSAI shape-tier HTTP backends: Hy4.1-Flash (8090) / NemoChonk (8091)
# ---------------------------------------------------------------------------
class _BSAI_ShapeTierHTTPBackend:
    """Llama 兼容外壳，转给本机形状引擎（OpenAI 兼容 /v1）。

    Strata 0.2.43/0.2.44 新增的两档（腾讯 Hy4.1-Flash、Mistral 5 Nano NemoChonk）
    在管理器里是同一种「形状档」，这里共用一套请求实现，子类只声明 MANAGER_NAME。
    """

    MANAGER_NAME = ""
    LABEL = ""
    DEFAULT_MODEL_ID = ""

    def __init__(self, n_ctx=32768, enable_thinking=False):
        self.n_ctx = n_ctx
        self.enable_thinking = bool(enable_thinking)
        self._mgr = None

    def _manager(self):
        if self._mgr is None:
            self._mgr = getattr(_bsai_load_strata_manager(), self.MANAGER_NAME)
        return self._mgr

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running()
        if not ok:
            raise ConnectionError(f"{self.LABEL} engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        payload = {
            "messages": messages or [],
            "max_tokens": kwargs.get("max_tokens", 8192),
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        mids = mgr.models()
        payload["model"] = mids[0] if mids else self.DEFAULT_MODEL_ID
        data = _json.dumps(payload).encode("utf-8")
        u = _up(mgr.base_url())

        s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
        s.settimeout(600); s.setblocking(True)
        s.connect((u.hostname, u.port or 80))
        try:
            conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=600)
            conn.sock = s
            conn.request("POST", u.path + "/chat/completions", body=data,
                         headers={"Content-Type": "application/json",
                                  "Authorization": "Bearer strata"})
            return _json.loads(conn.getresponse().read().decode("utf-8", "replace"))
        finally:
            s.close()

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


class _BSAI_Hy4HTTPBackend(_BSAI_ShapeTierHTTPBackend):
    """腾讯 Hy4.1-Flash 220B-A12B（strata-hy4 @127.0.0.1:8090）。"""
    MANAGER_NAME = "Hy4Manager"
    LABEL = "Hy4.1-Flash"
    DEFAULT_MODEL_ID = "Hy4.1-Flash"


class _BSAI_NemoChonkHTTPBackend(_BSAI_ShapeTierHTTPBackend):
    """Mistral 5 Nano NemoChonk-95B-A7B（strata-nemochonk @127.0.0.1:8091）。"""
    MANAGER_NAME = "NemoChonkManager"
    LABEL = "NemoChonk"
    DEFAULT_MODEL_ID = "NemoChonk-Nano-95B-A7B"


# BSAI Nemotron HTTP backend: same Llama-mimicking interface, routed to the
# local Nemotron 3.5 Bolt (llama.cpp @127.0.0.1:8085), auto-started by
# NemotronManager inside BSAI-LLM-Strata/strata_manager.py.
# ---------------------------------------------------------------------------
class _BSAI_NemotronHTTPBackend:
    """Mimics the subset of Llama used by BSAI_QwenPromptInference, routed to
    the local Nemotron 3.5 Bolt engine (llama.cpp, OpenAI-compatible @8085)."""

    def __init__(self, n_ctx=32768, quant_label=None):
        self.n_ctx = n_ctx
        self.quant_label = quant_label
        self._mgr = None

    def _manager(self):
        if self._mgr is None:
            self._mgr = _bsai_load_strata_manager().NemotronManager
        return self._mgr

    def create_chat_completion(self, messages=None, **kwargs):
        mgr = self._manager()
        ok, msg = mgr.ensure_running()
        if not ok:
            raise ConnectionError(f"Nemotron engine failed to start: {msg}")
        import json as _json
        import socket as _sk, http.client as _hc
        from urllib.parse import urlparse as _up

        max_tokens_val = kwargs.get("max_tokens", 4096)
        payload = {
            "messages": messages or [],
            "max_tokens": max_tokens_val,
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "stream": False,
        }
        mids = mgr.models()
        payload["model"] = mids[0] if mids else "Nemotron-3.5-Bolt-74B-A9B"
        data = _json.dumps(payload).encode("utf-8")
        u = _up(mgr.base_url())

        s = _sk.socket(_sk.AF_INET, _sk.SOCK_STREAM)
        s.settimeout(600); s.setblocking(True)
        s.connect((u.hostname, u.port or 80))
        try:
            conn = _hc.HTTPConnection(u.hostname, u.port or 80, timeout=600)
            conn.sock = s
            conn.request("POST", u.path + "/chat/completions", body=data,
                         headers={"Content-Type": "application/json",
                                  "Authorization": "Bearer strata"})
            return _json.loads(conn.getresponse().read().decode("utf-8", "replace"))
        finally:
            s.close()

    def close(self):
        try:
            mgr = self._manager()
            if mgr is not None:
                mgr.stop()
        except Exception as e:
            print(f"[BSAI] backend close: engine stop failed: {e}")


def _bsai_decode_console_output(raw):
    """Decode a Windows CLI's raw bytes regardless of its console code page.

    netstat / tasklist / nvidia-smi 等系统命令在中文 Windows 上按 GBK(cp936)
    输出。ComfyUI 以 UTF-8 模式运行时，subprocess 的 text=True 会在读取线程里
    抛 UnicodeDecodeError —— 线程直接死掉，输出全丢，调用方只能拿到空串。
    因此统一先收 bytes 再按 UTF-8 -> GBK 顺序解码。
    """
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw
    for _enc in ("utf-8", "gbk", "cp936"):
        try:
            return raw.decode(_enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", "replace")


def _bsai_stop_all_http_engines(except_backend=None):
    """Stop all BSAI HTTP LLM engines (Strata / NInfer / Nemotron / Flint)
    so switching backends frees VRAM without restarting ComfyUI.

    except_backend: the backend label currently being activated; its manager
    is skipped to avoid stopping an engine we are about to (re)start.
    """
    try:
        _m = _bsai_load_strata_manager()
    except Exception as e:
        print(f"[BSAI] stop_all_engines: cannot load strata_manager: {e}")
        return

    except_backend = str(except_backend or "")
    targets = [
        ("BSAI Basalt", getattr(_m, "BasaltManager", None)),
        ("BSAI Strata Qwen4", getattr(_m, "StrataQ4Manager", None)),
        ("BSAI Strata", _m.StrataManager),
        ("BSAI NInfer", _m.NInferManager),
        ("BSAI Nemotron", _m.NemotronManager),
        ("BSAI Flint", _m.FlintManager),
        ("BSAI DeepSeek", _m.DeepSeekManager),
        ("BSAI Glimmer", getattr(_m, "GlimmerManager", None)),
        ("BSAI Hy4", getattr(_m, "Hy4Manager", None)),
        ("BSAI NemoChonk", getattr(_m, "NemoChonkManager", None)),
        ("BSAI Qwen4", getattr(_m, "Qwen4Manager", None)),
    ]
    for label, mgr in targets:
        if mgr is None:
            continue
        if except_backend.startswith(label):
            continue
        try:
            # Only stop if the engine is actually running (health check) —
            # this avoids spurious logs when nothing was started.
            h = mgr.health(timeout=0.6)
            if h.get("ok"):
                mgr.stop()
                print(f"[BSAI] Auto-unloaded {label} engine (VRAM freed).")
        except Exception as e:
            # If health check fails, the engine is already down — nothing to do.
            pass
        # Orphan fallback: 若该引擎进程不是当前管理器拉起的（例如修复前
        # 重复加载留下的残留实例），mgr.stop() 是空操作、端口仍被占用。
        # 切换引擎必须真正释放显存/内存，故按端口兜底清理监听进程。
        try:
            from urllib.parse import urlparse as _up
            import subprocess as _sp
            _port = _up(mgr.base_url()).port
            if not _port:
                continue
            _net = _sp.run(["netstat", "-ano", "-p", "TCP"],
                           capture_output=True, timeout=15)
            for _line in _bsai_decode_console_output(_net.stdout).splitlines():
                if f":{_port}" in _line and "LISTENING" in _line:
                    _pid = _line.split()[-1]
                    if _pid.isdigit():
                        _sp.run(["taskkill", "/F", "/T", "/PID", _pid],
                                capture_output=True, timeout=15)
                        print(f"[BSAI] Auto-unloaded orphan engine on port "
                              f"{_port} (PID {_pid}).")
                        break
        except Exception:
            pass


def _bsai_release_llm_after_inference():
    """推理成功后立即释放 LLM 占用的显存与内存，再交还给后续渲染模型。

    背景：HTTP 后端（Strata-Qwen4 / NInfer / Flint / Qwen4 / Basalt /
    DeepSeek / Nemotron）的引擎是独立子进程，旧版 auto_unload 只调
    ``model.close()``（空操作）+ 清 ComfyUI 缓存，引擎进程树不退，
    ~12GB 显存 / ~20GB 内存一直占着，后续视频渲染只能走 block_swap 逐层搬运。

    这里：① 停掉所有本地 HTTP LLM 引擎（manager.stop() 终止进程树，
    并按端口 taskkill 兜底孤儿）；② 卸载本地 llama.cpp 常驻实例；
    ③ gc + torch.cuda.empty_cache + ComfyUI 缓存回收。
    """
    try:
        _bsai_stop_all_http_engines()
    except Exception as e:
        print(f"[BSAI] release_llm: stop http engines failed: {e}")
    try:
        _BSAI_QwenStorage.unload()
    except Exception as e:
        print(f"[BSAI] release_llm: storage unload failed: {e}")
    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mm.soft_empty_cache()
    except Exception:
        pass


class BSAI_QwenModelLoader:
    @classmethod
    def INPUT_TYPES(s):
        all_files = _bsai_list_llm_files()
        model_list = [f for f in all_files if "mmproj" not in f.lower() and os.path.splitext(f)[1].lower() in [".gguf", ".safetensors", ".bin", ".pth", ".pt"]]
        mmproj_list = ["None"] + [f for f in all_files if "mmproj" in f.lower() and os.path.splitext(f)[1].lower() in [".gguf", ".safetensors", ".bin"]]

        if not model_list:
            model_list = ["(place models in models/LLM)"]

        strata_quants = ["Auto (auto)", "Q2_0 (fastest)", "IQ2_XS (slightly better)", "IQ3_XXS (better)", "IQ3_S (best)"]

        return {
            "required": {
                "backend": (["llama.cpp (local GGUF)", "BSAI Strata HTTP (Qwen3.8-Flash-Next @127.0.0.1:8080)", "BSAI Nemotron HTTP (llama.cpp @127.0.0.1:8085)", "BSAI NInfer HTTP (local reverse @127.0.0.1:808x)", "BSAI Flint HTTP (Flint-40B @127.0.0.1:8082)", "BSAI DeepSeek HTTP (DeepSeek-V4.1-Flash @127.0.0.1:8083)", "BSAI Glimmer HTTP (Meta Muse-Glimmer 1.5 30B @127.0.0.1:8089)", "BSAI Glimmer NSFW HTTP (Muse-Glimmer 1.5 30B 最开放版 CHiPS-Abliterated @127.0.0.1:8089)", "BSAI Hy4 HTTP (腾讯 Hy4.1-Flash 220B-A12B @127.0.0.1:8090)", "BSAI NemoChonk HTTP (Mistral 5 Nano 95B-A7B @127.0.0.1:8091)", "BSAI Qwen4 HTTP (Qwen4-35B-A3B @127.0.0.1:8084)", "BSAI Strata Qwen4 HTTP (Qwen4-35B-A3B .strata @127.0.0.1:8086)", "BSAI Basalt HTTP (任选 .basalt 包 · Blackwell 专属 @127.0.0.1:8087)"],
                          {"default": "llama.cpp (local GGUF)",
                           "tooltip": "Strata(8080)/Nemotron(8085)/NInfer(8081+)/Flint(8082)/DeepSeek(8083)/Glimmer(8089)/Qwen4(8084)/Strata-Qwen4(8086)/Basalt(8087) are all local engines; the selected one is started automatically. Qwen4 has two separate backends: 8084 = UD GGUF on llama.cpp, 8086 = Compact/Balanced/Ultra .strata packs on strata-q4-lite. Basalt(8087) is a Blackwell-only (sm_120) Strata fork that reads its own .basalt packs — pick the pack in basalt_pack. Glimmer(8089) is the Meta Muse-Glimmer 1.5 30B multimodal model (GGUF + mmproj vision + DFlash-2 draft). Glimmer NSFW(8089) is the same engine running the CHiPS-Abliterated uncensored build (models/LLM/Muse-Glimmer-1.5-30B NSFW); the two Glimmer tiers are mutually exclusive on 8089 — picking one stops the other. Hy4(8090) is Tencent Hy4.1-Flash 220B-A12B (.strata SQ builds + Engram + Vision). NemoChonk(8091) is Mistral 5 Nano NemoChonk-95B-A7B (.strata Ultra/Compact + DMTP-5 + Vision)."}),
                "model_family": (["Qwen3-VL", "Qwen3.5-VL", "Qwen3.6-VL", "Qwen3.8-VL", "Qwen4-VL", "Gemma4"], {"default": "Qwen3.8-VL",
                                                                                                                   "tooltip": "Qwen4-VL = Qwen4-35B-A3B 系列（qwen4exp，文本+视觉）。本机 llama.cpp 0.3.38 引擎已原生支持该架构与 mmproj，视觉走通用 MTMD handler；老工作流里存成 Qwen3.8-VL 也能跑，只是不会按 Qwen4 家族取名。"}),
                "model_file": (model_list, {"tooltip": "Main model file (recommended .gguf) placed in ComfyUI/models/LLM/. DeepSeek-V4.1 系权重（arch=deepseek41/dflash/engram）在 llama.cpp 模式下会自动转由 8083 的 DeepSeek 引擎推理，下拉里可直接选。"}),
                "mmproj": (mmproj_list, {"default": "None", "tooltip": "Multimodal requires mmproj; for text-only you may select None."}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "context_length": ("INT", {"default": 32768, "min": -1, "max": 327680, "step": 256,
                                            "tooltip": "Context length; -1 = auto (32768), legacy workflows may save -1"}),
                "gpu_layers": ("INT", {"default": -1, "min": -1, "max": 9999, "step": 1}),
                "strata_quant": (strata_quants, {"default": "Auto (auto)", "tooltip": "Strata backend only: select quantization level; Auto picks the fastest"}),
                "ninfer_model": (["(Auto — first model found)"] + _bsai_ninfer_model_list(),
                                 {"default": "(Auto — first model found)",
                                  "tooltip": "NInfer backend only: which *.ninfer model to load (models/LLM). Changing it restarts the NInfer engine."}),
                "nemotron_model": (["(Auto — first model found)"] + _bsai_nemotron_model_list(),
                                 {"default": "(Auto — first model found)",
                                  "tooltip": "Nemotron backend only: which GGUF model to load (models/LLM/Nemotron, excludes mmproj). Changing it restarts llama.cpp."}),
                "flint_model": (["(Auto — first model found)"] + _bsai_flint_model_list(),
                                 {"default": "(Auto — first model found)",
                                  "tooltip": "Flint backend only: which GGUF model to load (models/LLM/flint). Changing it restarts the Flint llama.cpp engine."}),
                "deepseek_model": (["(Auto — detected build)"] + _bsai_deepseek_model_list(),
                                   {"default": "(Auto — detected build)",
                                    "tooltip": "DeepSeek backend only: which build to load (models/LLM/DeepSeek). Auto detects it from the shard names (IQ2_XXS/IQ2_XS/IQ1_M/UD-Q8_K_XL)."}),
                "qwen4_model": (["(Auto — first model found)"] + _bsai_qwen4_model_list(),
                                {"default": "(Auto — first model found)",
                                 "tooltip": "Qwen4 backend only: which Qwen4 GGUF to load (models/LLM, excludes mmproj). Changing it restarts the Qwen4 llama.cpp engine."}),
                "strata_q4_model": (["(Auto — first pack found)"] + _bsai_strata_q4_pack_list(),
                                    {"default": "(Auto — first pack found)",
                                     "tooltip": "Strata-Qwen4 backend only: which .strata pack folder to load (models/LLM, a folder holding Qwen4-35B-A3B-{Compact,Balanced,Ultra}.strata + PLE gguf)."}),
                "strata_q4_tier": (["Auto (按显存)", "Compact", "Balanced", "Ultra"],
                                   {"default": "Auto (按显存)",
                                    "tooltip": "Strata-Qwen4 backend only: .strata pack tier. Auto = Balanced on a 20 GB+ card, Compact otherwise. Ultra needs a 32 GB card to be fast."}),
                "strata_q4_ple": (["Auto (Q8_0 优先)", "PLE-Q4 (省内存)", "PLE-Q8_0 (更准)"],
                                  {"default": "Auto (Q8_0 优先)",
                                   "tooltip": "Strata-Qwen4 backend only: the PLE lookup table. Q8_0 is more precise but 21.8 GB of RAM; Q4 is 11.5 GB."}),
                "strata_q4_mtp": (["开（推荐）", "关"], {"default": "开（推荐）",
                                   "tooltip": "Strata-Qwen4 backend only: MTP draft layer (--mtp MTP.strata --spec 2).实测 1.1–1.6x，小显存可关掉省 VRAM。"}),
                "basalt_pack": (["(Auto — first pack found)"] + _bsai_basalt_pack_list(),
                                {"default": "(Auto — first pack found)",
                                 "tooltip": "Basalt backend only: which *.basalt pack to serve (models/LLM, recursive). Basalt 只读自有 .basalt 包，不读 .gguf/.strata；换包会自动重启 8087。"}),
                "basalt_kv": (["Auto", "nvfp4", "int8", "k8v4", "fp16", "fp8"], {"default": "Auto",
                              "tooltip": "Basalt backend only: KV cache 精度。Auto 按家族给默认（Qwen4/Qwen3.x=int8，Gemma=16bit，DeepSeek/ERNIE=fp8）。"}),
                "basalt_ctx": (["Auto (16384)", "8192", "16384", "32768", "65536", "131072"], {"default": "Auto (16384)",
                               "tooltip": "Basalt backend only: 上下文长度（engine.max-context）。最长 262144，越大越吃显存。"}),
            }
        }

    RETURN_TYPES = ("BSAI_QWEN_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "BSAI"

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        """后端专属的模型下拉允许“从别的机器带过来的旧值”。

        ComfyUI 默认把下拉值严格比对 INPUT_TYPES 的当前列表：模型换了目录、
        或工作流来自另一台机器时，整个 prompt 会直接 Validation failed，
        而那个下拉可能还是隐藏的（后端根本不是它），用户完全无从下手。
        这里放行，由 load() 在真正用到时回退到 Auto 并打印告警。
        """
        return True

    def load(self, backend, model_family, model_file, mmproj, enable_thinking, context_length, gpu_layers, strata_quant="Auto (auto)", ninfer_model="(Auto — first model found)", nemotron_model="(Auto — first model found)", flint_model="(Auto — first model found)", deepseek_model="(Auto — detected build)", qwen4_model="(Auto — first model found)", strata_q4_model="(Auto — first pack found)", strata_q4_tier="Auto (按显存)", strata_q4_ple="Auto (Q8_0 优先)", strata_q4_mtp="开（推荐）", basalt_pack="(Auto — first pack found)", basalt_kv="Auto", basalt_ctx="Auto (16384)"):
        # 兼容旧工作流: context_length=-1 (旧版 auto 语义) -> 默认 32768
        ctx = int(context_length)
        if ctx < 1024:
            ctx = 32768
        # 下拉里已不存在的旧值（文件搬走 / 工作流跨机器）回退到 Auto，
        # 否则引擎会拿一个不存在的路径去启动，报错还看不出原因。
        ninfer_model = _bsai_keep_or_auto(ninfer_model, _bsai_ninfer_model_list(), "ninfer_model")
        nemotron_model = _bsai_keep_or_auto(nemotron_model, _bsai_nemotron_model_list(), "nemotron_model")
        flint_model = _bsai_keep_or_auto(flint_model, _bsai_flint_model_list(), "flint_model")
        deepseek_model = _bsai_keep_or_auto(deepseek_model, _bsai_deepseek_model_list(),
                                            "deepseek_model", auto_label="(Auto — detected build)")
        qwen4_model = _bsai_keep_or_auto(qwen4_model, _bsai_qwen4_model_list(), "qwen4_model")
        # --- Basalt (Blackwell sm_120 专属，自有 .basalt 包，port 8087) ---
        # 也要排在 "BSAI Strata" 之前（"BSAI Basalt" 不会被它 startswith 命中，但保持就近一致）。
        if str(backend).startswith("BSAI Basalt"):
            _packs = _bsai_basalt_pack_list()
            if (basalt_pack and not str(basalt_pack).startswith("(Auto") and _packs
                    and basalt_pack not in _packs):
                print(f"[BSAI] basalt_pack '{basalt_pack}' 不在当前列表里，回退 Auto")
                basalt_pack = "(Auto — first pack found)"
            ctx_map = {"Auto (16384)": 16384, "8192": 8192, "16384": 16384,
                       "32768": 32768, "65536": 65536, "131072": 131072}
            bctx = ctx_map.get(str(basalt_ctx), 16384)
            bvis = _bsai_basalt_vision_mode()
            try:
                _m = _bsai_load_strata_manager()
                mgr = _m.BasaltManager
                # 一个包就要十几到几十 GB，先把别的 HTTP 引擎放掉
                _bsai_stop_all_http_engines(except_backend=backend)
                ok, msg = mgr.ensure_running(
                    model_label=None if str(basalt_pack).startswith("(Auto") else basalt_pack,
                    ctx=bctx,
                    kv=str(basalt_kv),
                    vision=bvis,
                )
                if not ok:
                    raise RuntimeError(f"Basalt 引擎启动失败: {msg}")
                print(f"[BSAI] Basalt: {msg}")
            except Exception as e:
                raise RuntimeError(
                    "Basalt 后端不可用："
                    f"{type(e).__name__}: {e}\n"
                    "需要：① 一张 Blackwell(sm_120) 显卡；② engines/basalt-0.7.1/"
                    "（bin/basalt.exe + serve/ + python venv）；③ models/LLM 下有 *.basalt 包"
                    "（HF jesdga/*-Basalt，.gguf/.strata 都不能直接喂给 Basalt）。"
                )
            return (_BSAI_BasaltHTTPBackend(n_ctx=bctx,
                                            pack=None if str(basalt_pack).startswith("(Auto") else basalt_pack,
                                            kv=str(basalt_kv),
                                            vision=bvis,
                                            enable_thinking=bool(enable_thinking)),)
        # --- Strata Qwen4 (.strata packs on strata-q4-lite, port 8086) ---
        # 注意：必须排在 "BSAI Strata" 之前，否则会被 8080 那条 startswith 吃掉。
        if str(backend).startswith("BSAI Strata Qwen4"):
            _packs = _bsai_strata_q4_pack_list()
            if strata_q4_model and not str(strata_q4_model).startswith("(Auto") and _packs \
                    and strata_q4_model not in _packs:
                print(f"[BSAI] strata_q4_model '{strata_q4_model}' 不在当前列表里，回退 Auto")
                strata_q4_model = "(Auto — first pack found)"
            tier_map = {"Auto (按显存)": "Auto", "Compact": "Compact",
                        "Balanced": "Balanced", "Ultra": "Ultra", "Auto": "Auto"}
            ple_map = {"Auto (Q8_0 优先)": "Auto", "PLE-Q4 (省内存)": "Q4",
                       "PLE-Q8_0 (更准)": "Q8_0", "Q4": "Q4", "Q8_0": "Q8_0"}
            try:
                _m = _bsai_load_strata_manager()
                mgr = _m.StrataQ4Manager
                # 22.6 GB 的 Balanced 档跟 8084 GGUF 抢显存，先把别的 HTTP 引擎放掉
                _bsai_stop_all_http_engines(except_backend=backend)
                info = mgr.pack_info(mgr.resolve_pack(strata_q4_model
                                                     if not str(strata_q4_model).startswith("(Auto") else None))
                if info.get("missing"):
                    print(f"[BSAI] Qwen4 Strata pack 还没齐: {'；'.join(info['missing'])}"
                          + (f"（下载中: {info['downloading'][:3]}）" if info.get("downloading") else ""))
                ok, msg = mgr.ensure_running(
                    model_label=None if str(strata_q4_model).startswith("(Auto") else strata_q4_model,
                    tier=tier_map.get(str(strata_q4_tier), "Auto"),
                    ple=ple_map.get(str(strata_q4_ple), "Auto"),
                    ctx=ctx,
                    use_mtp=(str(strata_q4_mtp) != "关"),
                )
                if not ok:
                    raise RuntimeError(f"Qwen4 Strata 引擎启动失败: {msg}")
                print(f"[BSAI] Qwen4 Strata: {msg}")
            except Exception as e:
                raise RuntimeError(
                    "Qwen4 Strata (.strata) 后端不可用："
                    f"{type(e).__name__}: {e}\n"
                    "需要：① models/LLM 下有 Compact/Balanced/Ultra.strata + PLE 表 + tokenizer/；"
                    "② Strata Control 0.1.75+（serve/server.py 认得 q4s）；"
                    "③ strata-q4-lite.exe（0.1.74，Strata 0.2.26 的 q4_lite 组件）。"
                )
            return (_BSAI_StrataQ4HTTPBackend(n_ctx=ctx,
                                             pack=None if str(strata_q4_model).startswith("(Auto") else strata_q4_model,
                                             tier=tier_map.get(str(strata_q4_tier), "Auto"),
                                             ple=ple_map.get(str(strata_q4_ple), "Auto"),
                                             use_mtp=(str(strata_q4_mtp) != "关"),
                                             enable_thinking=bool(enable_thinking)),)
        # --- Auto-unload: stop all other HTTP engines before starting the selected
        # one, so switching models/backends frees VRAM without restarting ComfyUI.
        _bsai_stop_all_http_engines(except_backend=backend)
        # --- Strata HTTP backend: skip llama.cpp loading entirely ---
        if str(backend).startswith("BSAI Strata"):
            # Parse quant label (含旧版中文标签映射)
            quant_map = {
                "Auto (auto)": None,
                "Auto (自动适配)": None,
                "Q2_0 (fastest)": "Q2_0",
                "Q2_0 (最快 / fastest)": "Q2_0",
                "IQ2_XS (slightly better)": "IQ2_XS",
                "IQ2_XS (略好 / better)": "IQ2_XS",
                "IQ3_XXS (better)": "IQ3_XXS",
                "IQ3_XXS (更好 / good)": "IQ3_XXS",
                "IQ3_S (best)": "IQ3_S",
                "IQ3_S (最好 / best quality)": "IQ3_S",
                # i18n 前本节点的旧版标签
                "Q2_0 (最快)": "Q2_0",
                "IQ2_XS (略好)": "IQ2_XS",
                "IQ3_XXS (更好)": "IQ3_XXS",
                "IQ3_S (最好)": "IQ3_S",
            }
            quant = quant_map.get(strata_quant, None)

            # Auto-check and start the Strata service
            try:
                import socket
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(2)
                result = s.connect_ex(("127.0.0.1", 8080))
                s.close()
                if result != 0:
                    print("[BSAI] Strata service is not running, auto-starting...")
                    # Call the ComfyUI API to start Strata
                    try:
                        import urllib.request
                        import json
                        # Try common ports
                        for port in [8188, 8191, 8000]:
                            try:
                                url = f"http://127.0.0.1:{port}/bsai/strata/start"
                                req = urllib.request.Request(url)
                                with urllib.request.urlopen(req, timeout=5) as resp:
                                    data = json.loads(resp.read().decode())
                                    if data.get("ok"):
                                        print(f"[BSAI] Strata started successfully (pid={data.get('pid')})")
                                        # Wait for the service to start
                                        import time
                                        for i in range(30):
                                            time.sleep(2)
                                            s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                                            s2.settimeout(2)
                                            r2 = s2.connect_ex(("127.0.0.1", 8080))
                                            s2.close()
                                            if r2 == 0:
                                                print("[BSAI] Strata service is ready")
                                                break
                                        break
                            except Exception:
                                continue
                    except Exception as e:
                        print(f"[BSAI] Auto-start Strata failed: {e}")
                        print("[BSAI] Please run START-HERE.bat to start the Strata service manually")
            except Exception:
                pass

            return (_BSAI_StrataHTTPBackend(n_ctx=ctx, quant_label=quant),)

        # --- Nemotron HTTP backend: talk to the local llama.cpp engine ---
        if str(backend).startswith("BSAI Nemotron"):
            try:
                _m = _bsai_load_strata_manager()
                _mp = None if str(nemotron_model).startswith("(Auto") else str(nemotron_model)
                ok, msg = _m.NemotronManager.ensure_running(model_path=_mp)
                if not ok:
                    raise RuntimeError(f"Nemotron engine failed to start: {msg}")
                print(f"[BSAI] Nemotron service ready @{_m.NemotronManager.base_url()}")
            except Exception as e:
                print(f"[BSAI] Auto-start Nemotron failed: {e}")
                print("[BSAI] 请确认 llama.cpp 已放入 BSAI-LLM-Strata/Nemotron/llama.cpp/，"
                      "模型已下载到 models/LLM/Nemotron/")
            return (_BSAI_NemotronHTTPBackend(n_ctx=ctx),)

        # --- NInfer HTTP backend: talk to the AI蛮子 ninfer-serve engine ---
        if str(backend).startswith("BSAI NInfer"):
            try:
                _m = _bsai_load_strata_manager()
                ok, msg = _m.NInferManager.ensure_running()
                if not ok:
                    raise RuntimeError(f"NInfer engine failed to start: {msg}")
                print(f"[BSAI] NInfer service ready @{_m.NInferManager.base_url()}")
            except Exception as e:
                print(f"[BSAI] Auto-start NInfer failed: {e}")
                print("[BSAI] Please check BSAI-FLUX3-ComfyUI/engine/ and *.ninfer model in models/LLM")
            return (_BSAI_NInferHTTPBackend(n_ctx=ctx, ninfer_model=ninfer_model),)

        # --- Flint HTTP backend: talk to the local Flint 40B llama.cpp engine ---
        if str(backend).startswith("BSAI Flint"):
            try:
                _m = _bsai_load_strata_manager()
                _fp = None if str(flint_model).startswith("(Auto") else str(flint_model)
                ok, msg = _m.FlintManager.ensure_running(model_path=_fp)
                if not ok:
                    raise RuntimeError(f"Flint engine failed to start: {msg}")
                print(f"[BSAI] Flint service ready @{_m.FlintManager.base_url()}")
            except Exception as e:
                print(f"[BSAI] Auto-start Flint failed: {e}")
                print("[BSAI] 请确认 llama-server.exe 已就位（BSAI-LLM-Strata/flint/llama.cpp/ 或整合包根 BSAI-llama.cpp/），"
                      "模型已下载到 models/LLM/flint/")
            return (_BSAI_FlintHTTPBackend(n_ctx=ctx, flint_model=flint_model, enable_thinking=enable_thinking),)

        # --- DeepSeek HTTP backend: talk to the local DeepSeek-V4.1-Flash Strata engine ---
        if str(backend).startswith("BSAI DeepSeek"):
            try:
                _m = _bsai_load_strata_manager()
                _db = None if str(deepseek_model).startswith("(Auto") else str(deepseek_model)
                ok, msg = _m.DeepSeekManager.ensure_running(model_build=_db)
                if not ok:
                    raise RuntimeError(f"DeepSeek engine failed to start: {msg}")
                print(f"[BSAI] DeepSeek service ready @{_m.DeepSeekManager.base_url()}")
            except Exception as e:
                print(f"[BSAI] Auto-start DeepSeek failed: {e}")
                print("[BSAI] 请确认 Strata runtime 已安装 (先跑一次 Qwen3.8-Flash-Next 后端), "
                      "且 DeepSeek GGUF 分片已下载到 models/LLM/DeepSeek/")
            return (_BSAI_DeepSeekHTTPBackend(n_ctx=ctx, deepseek_build=deepseek_model, enable_thinking=enable_thinking),)

        # --- Glimmer NSFW（CHiPS-Abliterated 最开放版）：同一颗引擎 @8089，互斥切换 ---
        # 必须放在标准档判断之前：前缀带 "BSAI Glimmer" 会被上面的 startswith 先吃掉。
        if str(backend).startswith("BSAI Glimmer NSFW"):
            try:
                _m = _bsai_load_strata_manager()
                ok, msg = _m.GlimmerManager.ensure_running(tier="glimmer-nsfw")
                if not ok:
                    raise RuntimeError(f"Glimmer NSFW engine failed to start: {msg}")
                print(f"[BSAI] Glimmer NSFW service ready @{_m.GlimmerManager.base_url()}")
            except Exception as e:
                print(f"[BSAI] Auto-start Glimmer NSFW failed: {e}")
                print("[BSAI] 请确认 Strata runtime 已安装 (先跑一次 Qwen3.8-Flash-Next 后端), "
                      "且 CHiPS-Abliterated 主模型 + mmproj / dflash 侧车已下载到 "
                      "models/LLM/Muse-Glimmer-1.5-30B NSFW/")
            return (_BSAI_GlimmerHTTPBackend(n_ctx=ctx, enable_thinking=enable_thinking,
                                            tier="glimmer-nsfw"),)

        # --- Glimmer HTTP backend: talk to the local Muse-Glimmer 1.5 30B Strata engine ---
        if str(backend).startswith("BSAI Glimmer"):
            try:
                _m = _bsai_load_strata_manager()
                ok, msg = _m.GlimmerManager.ensure_running(tier="glimmer")
                if not ok:
                    raise RuntimeError(f"Glimmer engine failed to start: {msg}")
                print(f"[BSAI] Glimmer service ready @{_m.GlimmerManager.base_url()}")
            except Exception as e:
                print(f"[BSAI] Auto-start Glimmer failed: {e}")
                print("[BSAI] 请确认 Strata runtime 已安装 (先跑一次 Qwen3.8-Flash-Next 后端), "
                      "且 Muse-Glimmer 主模型 GGUF / mmproj / dflash 侧车已下载到 models/LLM/glimmer/")
            return (_BSAI_GlimmerHTTPBackend(n_ctx=ctx, enable_thinking=enable_thinking,
                                            tier="glimmer"),)

        # --- Hy4.1-Flash / NemoChonk：Strata 0.2.43 / 0.2.44 新增的两条形状档 ---
        # 两者都是 .strata 主包 + 侧车（Engram/Vision、DMTP-5/Vision），由管理器按本机
        # models/LLM/<家族>/ 扫到的 build 生成配置并拉起 8090 / 8091。
        for _prefix, _mgr_name, _cls, _label, _dir, _need in (
            ("BSAI Hy4", "Hy4Manager", _BSAI_Hy4HTTPBackend,
             "Hy4.1-Flash", "Hy4.1-Flash",
             "Hy4-Flash-SQ-64.strata + Hy4-Flash-Engram-Q8.strata + Hy4-Flash-Vision.strata + tokenizer.json"),
            ("BSAI NemoChonk", "NemoChonkManager", _BSAI_NemoChonkHTTPBackend,
             "NemoChonk", "NemoChonk",
             "NemoChonk-Nano-95B-A7B-Ultra.strata + DMTP5 + Vision 侧车 + tokenizer/"),
        ):
            if not str(backend).startswith(_prefix):
                continue
            try:
                _m = _bsai_load_strata_manager()
                ok, msg = getattr(_m, _mgr_name).ensure_running()
                if not ok:
                    raise RuntimeError(f"{_label} engine failed to start: {msg}")
                print(f"[BSAI] {_label} service ready @{getattr(_m, _mgr_name).base_url()}")
            except Exception as e:
                print(f"[BSAI] Auto-start {_label} failed: {e}")
                print(f"[BSAI] 请确认 Strata runtime 已安装，且 {_need} 已下载到 models/LLM/{_dir}/")
            return (_cls(n_ctx=ctx, enable_thinking=enable_thinking),)

        # --- Qwen4 HTTP backend: 本地 llama.cpp 引擎（b12977+，MTP 开启）---
        if str(backend).startswith("BSAI Qwen4"):
            try:
                _m = _bsai_load_strata_manager()
                _q4 = None if str(qwen4_model).startswith("(Auto") else str(qwen4_model)
                ok, msg = _m.Qwen4Manager.ensure_running(model_path=_q4, n_ctx=ctx)
                if not ok:
                    raise RuntimeError(f"Qwen4 engine failed to start: {msg}")
                print(f"[BSAI] Qwen4 service ready @{_m.Qwen4Manager.base_url()} "
                      f"(MTP {'on' if _m.Qwen4Manager.spec_flags() else 'off'})")
            except Exception as e:
                print(f"[BSAI] Auto-start Qwen4 failed: {e}")
                print("[BSAI] 请确认 BSAI-llama.cpp 的引擎已升级到 b12977+（支持 qwen4exp），"
                      "且 Qwen4-35B-A3B Q4_K_S 分片在 models/LLM/UD-Q4_K_S/")
            return (_BSAI_Qwen4HTTPBackend(n_ctx=ctx, qwen4_model=qwen4_model,
                                           enable_thinking=enable_thinking),)

        if model_file is None or str(model_file).startswith("(place models") or str(model_file).startswith("（请把模型放到"):
            raise RuntimeError("No model file found. Please place the model in ComfyUI/models/LLM/ and restart.")

        # --- llama.cpp 模式下误选 DeepSeek-V4.1 系权重：自动转 8083 引擎 ---
        # 详见文件上方 _BSAI_DEEPSEEK_GGUF_ARCHS 的原因说明。这里只做两件事：
        # ① 用 GGUF 头里的 arch 判类型（只读前几 KB，有缓存，不碰权重）；
        # ② 交给 DeepSeekManager 推理，日志把"为什么不是 llama.cpp 在跑"说清楚。
        _llm_abs = os.path.join(folder_paths.models_dir, "LLM", str(model_file))
        _arch = _bsai_gguf_architecture(_llm_abs) if os.path.exists(_llm_abs) else ""
        if _arch in _BSAI_DEEPSEEK_GGUF_ARCHS:
            _build = _bsai_deepseek_build_for_file(model_file)
            _kind = {"deepseek41": "DeepSeek-V4.1 主干权重",
                     "dflash": "DSpark 投机解码 draft 头",
                     "engram": "engram 记忆表"}.get(_arch, _arch)
            print(f"[BSAI QwenLoader] '{model_file}' 是 {_kind}（GGUF arch={_arch}），"
                  "llama.cpp 进程内无法推理；已自动转 DeepSeek 引擎(8083) 推理，"
                  f"build={_build or '(Auto — detected build)'}。")
            try:
                _m = _bsai_load_strata_manager()
                ok, msg = _m.DeepSeekManager.ensure_running(model_build=_build)
                if not ok:
                    raise RuntimeError(f"DeepSeek engine failed to start: {msg}")
                print(f"[BSAI] DeepSeek service ready @{_m.DeepSeekManager.base_url()}")
            except Exception as e:
                raise RuntimeError(
                    f"'{model_file}' 属于 DeepSeek-V4.1 系（GGUF arch={_arch}），"
                    "只能由 8083 的 DeepSeek 引擎推理，但引擎启动失败：\n"
                    f"{e}\n"
                    "排查：models/LLM/DeepSeek 下的权重与 pack 是否就绪；"
                    "日志见 BSAI-LLM-Strata/deepseek-1214-engine.log")
            return (_BSAI_DeepSeekHTTPBackend(n_ctx=ctx, deepseek_build=_build,
                                              enable_thinking=enable_thinking),)

        if model_family in ("Qwen3-VL", "Qwen3.5-VL", "Qwen3.6-VL", "Qwen3.8-VL", "Qwen4-VL", "Gemma4"):
            # "无" 为旧版哨兵标签：兼容老工作流 JSON 保存值
            if str(mmproj) in ("None", "无"):
                raise RuntimeError(
                    f"{model_family} is a multimodal model and requires an mmproj file.\n" +
                    "Please select the matching mmproj file in the 'mmproj' option."
                )

        config = {
            "family": model_family,
            "model": model_file,
            "mmproj": mmproj,
            "think": bool(enable_thinking),
            "n_ctx": ctx,
            "n_gpu_layers": int(gpu_layers),
        }
        model = _BSAI_QwenStorage.load(config)
        return (model,)


class BSAI_QwenPromptInference:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "qwen_model": ("BSAI_QWEN_MODEL",),
                "text": ("STRING", {"default": "", "multiline": True, "tooltip": "Input text content for prompt reverse-engineering"}),
                "system_prompt": ("STRING", {"default": "Analyze the input and generate a detailed description.", "multiline": True}),
                "max_tokens": ("INT", {"default": 8192, "min": 20, "max": 65536, "step": 1}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 20, "min": 0, "max": 200, "step": 1}),
                "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.01}),
                "frequency_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "presence_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
                "auto_unload": ("BOOLEAN", {"default": True, "tooltip": "Immediately release LLM VRAM (~16GB) after inference to avoid OOM for later models. Disable when chaining multiple nodes on the same model."}),
                # 放在最后：widgets_values 是按位置存的，插在中间会让老工作流的参数错位
                "output_style": (BSAI_OUTPUT_STYLES, {"default": "精简完整（推荐）", "tooltip": "输出风格：精简完整=只留可执行信息但条目一条不漏（长分镜/多段脚本首选）；极简要点=更狠的压缩；不加约束=沿用系统提示词原样。"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    CATEGORY = "BSAI"

    def run(self, qwen_model, text, system_prompt, max_tokens, temperature, top_p, top_k, repeat_penalty, frequency_penalty, presence_penalty, seed, auto_unload, output_style="精简完整（推荐）"):
        llm = qwen_model

        if not hasattr(llm, 'create_chat_completion'):
            raise TypeError(f"Invalid model input: expected a Llama model object but got {type(llm).__name__}. Please check the workflow wiring and connect the 'qwen_model' input to the correct model loader output.")

        messages = []
        system_text = _bsai_apply_output_style(system_prompt, output_style)
        if system_text:
            messages.append({"role": "system", "content": system_text})

        prompt_text = (text or "").strip()
        if not prompt_text:
            raise ValueError("Input text must not be empty.")
        prompt_text = _bsai_style_user_hint(output_style, prompt_text)
        prompt_text = _bsai_style_prefix(output_style) + prompt_text

        messages.append({"role": "user", "content": prompt_text})

        try:
            max_tokens_val = int(max_tokens)
        except (TypeError, ValueError):
            raise TypeError(f"max_tokens must be an integer, but got {type(max_tokens).__name__}. Please check the workflow wiring.")

        try:
            top_k_val = int(top_k)
        except (TypeError, ValueError):
            raise TypeError(f"top_k must be an integer, but got {type(top_k).__name__}. Please check the workflow wiring.")

        params = {
            "max_tokens": max_tokens_val,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": top_k_val,
            "repeat_penalty": float(repeat_penalty),
            "frequency_penalty": float(frequency_penalty),
            "presence_penalty": float(presence_penalty),
            "seed": _bsai_normalize_seed(seed),
            "stream": False,
            "stop": ["</s>"],
        }

        _bsai_reset_llm_state(llm)
        try:
            out = _bsai_call_chat_completion(llm, messages=messages, params=params)
        except RuntimeError as e:
            if "Context Shift is explicitly disabled" in str(e):
                current_n_ctx = getattr(llm, "n_ctx", "unknown")
                raise RuntimeError(
                    "Context Shift is explicitly disabled by the C++ backend "
                    "(M-RoPE models do not support context sliding window).\n"
                    f"Current n_ctx = {current_n_ctx}, which cannot hold the full conversation.\n"
                    "Please increase 'context_length' in the BSAI_QwenModelLoader node:\n"
                    "  - text-only: 16384 recommended\n"
                    "  - with images/video: 32768 or higher recommended\n"
                    f"Original error: {e}"
                ) from e
            raise

        try:
            text = out["choices"][0]["message"]["content"]
        except Exception:
            text = str(out)

        if not text:
            # 思考模型: max_tokens 在未闭合的思考块内耗尽时 content 为空,
            # 全部生成内容在 reasoning_content 中。
            try:
                reasoning = out["choices"][0]["message"].get("reasoning_content")
            except Exception:
                reasoning = None
            if reasoning:
                print("[BSAI] 警告: 模型把 max_tokens 全部用于思考, 正文为空, 已回退输出思考内容。"
                      "建议关闭 enable_thinking 或增大 max_tokens。")
                text = reasoning

        # Strata HTTP may return None; fall back to an empty string
        if text is None:
            text = ""

        if str(output_style or "").strip() in ("精简完整（推荐）", "极简要点"):
            text = _bsai_enforce_asset_index(text)

        if auto_unload:
            _bsai_release_llm_after_inference()

        return (text.lstrip().removeprefix(": ").strip(),)


def _bsai_get_temp_dir():
    temp_dir = Path(folder_paths.get_temp_directory()) / "bsai_multimodal"
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir


def _bsai_cleanup_old_temp_files(temp_dir, max_age_seconds=3600):
    try:
        now = time.time()
        for f in temp_dir.iterdir():
            if f.is_file() and now - f.stat().st_mtime > max_age_seconds:
                f.unlink()
    except Exception:
        pass


def _bsai_save_tensor_as_image(img_tensor, save_path, max_size=1536):
    if img_tensor is None:
        return None
    if hasattr(img_tensor, 'cpu'):
        if img_tensor.dim() == 4:
            img_tensor = img_tensor[0]
        img_np = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
    else:
        img_np = img_tensor
    if img_np.shape[-1] == 3:
        img = Image.fromarray(img_np)
    elif img_np.shape[-1] == 4:
        img = Image.fromarray(img_np[:, :, :3])
    else:
        img = Image.fromarray(img_np)
    # 限制图像最大边长，防止 CLIP 编码器因分辨率过大而失败
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        new_size = (int(w * scale), int(h * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    img.save(save_path, quality=95)
    return str(save_path)


def _bsai_extract_video_frames(video_path, max_frames=8):
    if not video_path or not os.path.exists(video_path):
        return []
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []
    count = min(max_frames, total_frames)
    if count == 1:
        indices = [0]
    else:
        indices = [int(i * (total_frames - 1) / (count - 1)) for i in range(count)]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
    cap.release()
    return frames


def _bsai_get_video_path(video_input):
    if video_input is None:
        return None
    if hasattr(video_input, 'get_stream_source'):
        return video_input.get_stream_source()
    if isinstance(video_input, str):
        return video_input
    return None


# ---------------------------------------------------------------------------
# Audio helpers: ComfyUI AUDIO dict -> numpy mono / base64 wav, plus offline
# Whisper large-v3 ASR across the multi-GPU package:
#   - "auto"      -> persistent subprocess worker running in python_embeded
#                    (torch+xpu) so Whisper lives on the idle Intel iGPU and
#                    never touches the 5090 that hosts the LLM.
#   - "cuda"      -> inline fp16 on the local 5090 (fast but uses ~3GB VRAM)
#   - "cpu"       -> inline fp32 on CPU (slow, zero GPU use)
# ---------------------------------------------------------------------------
_BSAI_WHISPER_CACHE = {}
_BSAI_WHISPER_WORKER = None
_BSAI_WHISPER_WORKER_LOG = None
_BSAI_WHISPER_WORKER_LOG_PATH = None


def _bsai_comfy_audio_to_np(audio_input):
    """ComfyUI AUDIO dict {"waveform": tensor, "sample_rate": int} -> (np.float32 mono, sr) or (None, None)."""
    try:
        if not isinstance(audio_input, dict):
            return None, None
        wf = audio_input.get("waveform")
        if wf is None:
            return None, None
        sr = int(audio_input.get("sample_rate", 16000) or 16000)
        a = wf.detach().cpu().float()
        if a.ndim == 3:
            a = a[0]  # take first item in batch
        if a.ndim == 2:
            # channels-first (C,T) vs channels-last (T,C): T is the longer dim
            if a.shape[0] >= a.shape[1]:
                a = a.mean(dim=1)
            else:
                a = a.mean(dim=0)
        a = a.numpy()
        if a.ndim != 1:
            a = a.reshape(-1)
        return a.astype(np.float32), sr
    except Exception:
        return None, None


def _bsai_asr_fmt_ts(sec):
    """秒 -> 'mm:ss' 时间戳（分段转写用）。"""
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = int(round(sec - m * 60))
    if s >= 60:
        m += 1
        s -= 60
    return f"{m:02d}:{s:02d}"


def _bsai_asr_lang_code(label):
    """'中文 (zh)' -> 'zh'；'自动检测'/'未知' -> None（不传 language，Whisper 自行检测）。"""
    import re as _re
    m = _re.search(r"\(([a-z]{2})\)", str(label or ""))
    return m.group(1) if m else None


# 低于该 RMS(约-49dBFS)的 30s 块视为静音, 直接标注跳过, 不进 Whisper
# (防止长前奏/间奏静音段触发 Whisper 幻觉文本, 同时省推理时间)
_BSAI_ASR_SILENCE_RMS = 0.0035


def _bsai_asr_transcribe_segments(audio_16k, proc, model, dev, language=None):
    """30s 分块转写 -> 带时间戳的分段文本。

    每块: 静音(RMS<阈值)标「（无人声）」跳过; 其余 generate(强制 language) 转写,
    空结果标「（无人声/纯音乐）」。输出格式 '[mm:ss-mm:ss] 文本' 每行一段,
    为下游 LLM 提供歌词时间轴锚点。
    """
    win = 30 * 16000
    segs = []
    gen_kw = {"task": "transcribe"}
    if language:
        gen_kw["language"] = language
    for i in range(0, len(audio_16k), win):
        chunk = audio_16k[i:i + win]
        if len(chunk) < 8000:  # skip <0.5s tail
            continue
        t0, t1 = i / 16000.0, (i + len(chunk)) / 16000.0
        ts = f"[{_bsai_asr_fmt_ts(t0)}-{_bsai_asr_fmt_ts(t1)}]"
        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
        if rms < _BSAI_ASR_SILENCE_RMS:
            segs.append(f"{ts}（无人声）")
            continue
        inputs = proc(chunk, sampling_rate=16000, return_tensors="pt")
        feat = inputs.input_features.to(dev).to(model.dtype)
        import torch as _t
        with _t.no_grad():
            pred = model.generate(feat, **gen_kw)
        text = proc.batch_decode(pred, skip_special_tokens=True)[0].strip()
        segs.append(f"{ts} {text}" if text else f"{ts}（无人声/纯音乐）")
    return "\n".join(segs)


def _bsai_audio_to_temp_wav(audio_input, temp_dir):
    """ComfyUI AUDIO dict -> temp wav path (for the XPU worker), or None."""
    audio, sr = _bsai_comfy_audio_to_np(audio_input)
    if audio is None:
        return None
    try:
        import soundfile as sf
        p = os.path.join(str(temp_dir), f"whisper_{int(time.time()*1000)}.wav")
        sf.write(p, audio, int(sr))
        return p
    except Exception:
        return None


def _bsai_get_whisper_worker():
    """Spawn (once) the persistent XPU whisper worker in python_embeded.
    The worker warms up its XPU JIT on first launch (can take minutes), then
    stays resident and answers stdin JSON requests line by line."""
    global _BSAI_WHISPER_WORKER
    if _BSAI_WHISPER_WORKER is not None and _BSAI_WHISPER_WORKER.poll() is None:
        return _BSAI_WHISPER_WORKER
    import subprocess
    import sys as _sys
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.realpath(os.path.join(here, "..", "..", "..", ".."))
    xpu_py = os.path.join(repo_root, "python_embeded", "python.exe")
    if not os.path.exists(xpu_py):
        xpu_py = _sys.executable
    worker_script = os.path.join(here, "_bsai_whisper_worker.py")
    if not os.path.exists(worker_script):
        raise FileNotFoundError(f"Whisper worker script not found: {worker_script}")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    # worker 的加载日志（模型缺失、XPU 不可用、transformers 报错等）必须落盘，
    # 否则进程一死就只剩一句 "exited unexpectedly"，真实原因永远看不到。
    global _BSAI_WHISPER_WORKER_LOG, _BSAI_WHISPER_WORKER_LOG_PATH
    _BSAI_WHISPER_WORKER_LOG_PATH = os.path.join(here, "_bsai_whisper_worker.err.log")
    try:
        if (os.path.exists(_BSAI_WHISPER_WORKER_LOG_PATH)
                and os.path.getsize(_BSAI_WHISPER_WORKER_LOG_PATH) > 2 * 1024 * 1024):
            os.remove(_BSAI_WHISPER_WORKER_LOG_PATH)
    except OSError:
        pass
    try:
        _BSAI_WHISPER_WORKER_LOG = open(_BSAI_WHISPER_WORKER_LOG_PATH, "ab")
    except OSError:
        _BSAI_WHISPER_WORKER_LOG = subprocess.DEVNULL
    p = subprocess.Popen(
        [xpu_py, "-X", "utf8", worker_script],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=_BSAI_WHISPER_WORKER_LOG,
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
    )
    _BSAI_WHISPER_WORKER = p
    return p


def _bsai_whisper_worker_stderr_tail(lines=20):
    """Return the tail of the whisper worker's stderr log (may be empty)."""
    p = _BSAI_WHISPER_WORKER_LOG_PATH
    if not p or not os.path.exists(p):
        return ""
    try:
        with open(p, "rb") as f:
            raw = f.read()
    except OSError:
        return ""
    text = _bsai_decode_console_output(raw).splitlines()
    return "\n".join(text[-lines:]).strip()


def _bsai_whisper_via_worker(wav_path, language=None):
    import json as _json
    p = _bsai_get_whisper_worker()
    try:
        p.stdin.write(_json.dumps({"wav": wav_path, "language": language}) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
    except (BrokenPipeError, OSError):
        line = ""
    if not line:
        tail = _bsai_whisper_worker_stderr_tail()
        msg = "Whisper worker exited unexpectedly while transcribing."
        if tail:
            msg += "\nworker stderr tail:\n" + tail
        raise RuntimeError(msg)
    resp = _json.loads(line)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "Whisper worker transcription failed."))
    return resp.get("text", "")


def _bsai_whisper_inline(audio, sr, device, language=None):
    """Inline whisper transcription inside the ComfyUI process (CUDA fp16 / CPU fp32)."""
    global _BSAI_WHISPER_CACHE
    import torch as _t
    import warnings as _w
    _w.filterwarnings("ignore")
    if "proc" not in _BSAI_WHISPER_CACHE or _BSAI_WHISPER_CACHE.get("dev") != device:
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
        md = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "whisper", "whisper-large-v3"))
        if not os.path.isdir(md):
            raise FileNotFoundError(f"Whisper model directory not found: {md}")
        proc = WhisperProcessor.from_pretrained(md, local_files_only=True)
        if device == "cuda" and not _t.cuda.is_available():
            device = "cpu"
        dtype = _t.float16 if device == "cuda" else _t.float32
        mdl = WhisperForConditionalGeneration.from_pretrained(
            md, torch_dtype=dtype, local_files_only=True).to(device).eval()
        _BSAI_WHISPER_CACHE.update(proc=proc, mdl=mdl, dev=device)
    proc, mdl, dev = _BSAI_WHISPER_CACHE["proc"], _BSAI_WHISPER_CACHE["mdl"], _BSAI_WHISPER_CACHE["dev"]
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return _bsai_asr_transcribe_segments(
        np.asarray(audio, dtype=np.float32), proc, mdl, dev, language=language)


def _bsai_xpu_available():
    """True only when torch.xpu is present AND has a usable Intel device."""
    try:
        import torch as _t
        return getattr(_t, "xpu", None) is not None and bool(_t.xpu.is_available())
    except Exception:
        return False


def _bsai_whisper_transcribe(audio_input, device_pref, temp_dir, language=None):
    """Dispatch ASR by device preference.

    Accepts both the canonical English dropdown values and the legacy Chinese ones:
      auto(=Auto (Intel XPU preferred)) -> XPU worker when the Intel iGPU is usable,
      otherwise the NVIDIA GPU inline (CPU fallback inside the inline loader).
      gpu  -> inline fp16 on the NVIDIA GPU.
      cpu  -> inline CPU.
    """
    pref = str(device_pref or "").strip()
    low = pref.lower()
    if pref.startswith("本机CPU") or low.startswith("cpu"):
        audio, sr = _bsai_comfy_audio_to_np(audio_input)
        if audio is None:
            return ""
        return _bsai_whisper_inline(audio, sr, "cpu", language=language)
    if pref.startswith("本机GPU") or low.startswith("gpu") or "cuda" in low:
        audio, sr = _bsai_comfy_audio_to_np(audio_input)
        if audio is None:
            return ""
        return _bsai_whisper_inline(audio, sr, "cuda", language=language)
    # auto: resident XPU worker only if the Intel iGPU can actually run torch.xpu;
    # on a machine without XPU the worker would silently fall back to CPU and turn
    # a 3GB model into a multi-minute crawl, so use the NVIDIA GPU inline instead.
    if not _bsai_xpu_available():
        audio, sr = _bsai_comfy_audio_to_np(audio_input)
        if audio is None:
            return ""
        return _bsai_whisper_inline(audio, sr, "cuda", language=language)
    wav_path = _bsai_audio_to_temp_wav(audio_input, temp_dir)
    if not wav_path:
        return ""
    return _bsai_whisper_via_worker(wav_path, language=language)


def _bsai_comfy_audio_to_wav_b64(audio_input):
    """ComfyUI AUDIO dict -> base64-encoded WAV string for OpenAI input_audio content, or None."""
    audio, sr = _bsai_comfy_audio_to_np(audio_input)
    if audio is None:
        return None
    try:
        import io
        import base64 as _b64
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio, int(sr), format="WAV")
        return _b64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


class BSAI_QwenMultimodalInference:
    # Dropdown options for the ASR inputs. INPUT_TYPES and VALIDATE_INPUTS both
    # read these, so the offered list and the accepted values cannot drift apart.
    AUDIO_MODE_OPTIONS = ["Local ASR transcription", "Native audio modality"]
    WHISPER_DEVICE_OPTIONS = ["Auto (Intel XPU preferred)", "GPU CUDA (fastest)", "CPU (no GPU)"]
    WHISPER_LANGUAGE_OPTIONS = ["Chinese (zh)", "Auto detect", "English (en)", "Japanese (ja)", "Korean (ko)"]

    # The Chinese labels these three lists carried before they were translated.
    # Workflows saved with them are still accepted (see VALIDATE_INPUTS) and
    # run() maps them to the English values; they are not offered in the UI.
    LEGACY_AUDIO_MODE = {
        "本地ASR转写（推荐：兼容所有模型，提取字幕）": "Local ASR transcription",
        "原生音频模态（input_audio：需Omni/音频模型）": "Native audio modality",
    }
    LEGACY_WHISPER_DEVICE = {
        "自动（Intel核显XPU优先，不占5090显存）": "Auto (Intel XPU preferred)",
        "本机GPU CUDA（5090，最快但占~3GB显存）": "GPU CUDA (fastest)",
        "CPU（最慢，零GPU占用）": "CPU (no GPU)",
    }
    LEGACY_WHISPER_LANGUAGE = {
        "中文 (zh)": "Chinese (zh)", "自动检测": "Auto detect",
        "英语 (en)": "English (en)", "日语 (ja)": "Japanese (ja)", "韩语 (ko)": "Korean (ko)",
    }

    @classmethod
    def VALIDATE_INPUTS(cls, audio_mode=None, whisper_device=None, whisper_language=None):
        # These three inputs are the only ones named here, which is exactly what
        # exempts them from the built-in combo check (execution.py skips the
        # check for inputs listed in validate_function_inputs). A **kwargs
        # signature would exempt every input of this node, model file names too.
        checks = (
            ("audio_mode", audio_mode, cls.AUDIO_MODE_OPTIONS, cls.LEGACY_AUDIO_MODE),
            ("whisper_device", whisper_device, cls.WHISPER_DEVICE_OPTIONS, cls.LEGACY_WHISPER_DEVICE),
            ("whisper_language", whisper_language, cls.WHISPER_LANGUAGE_OPTIONS, cls.LEGACY_WHISPER_LANGUAGE),
        )
        for name, value, options, legacy in checks:
            if value is None or value in options or value in legacy:
                continue
            return "Invalid %s: %s" % (name, value)
        return True

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "qwen_model": ("BSAI_QWEN_MODEL",),
                "text": ("STRING", {"default": "", "multiline": True, "tooltip": "Input text content for prompt reverse-engineering"}),
                "system_prompt": ("STRING", {"default": "Analyze the input and generate a detailed description.", "multiline": True}),
                "max_tokens": ("INT", {"default": 8192, "min": 20, "max": 65536, "step": 1}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 20, "min": 0, "max": 200, "step": 1}),
                "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.01}),
                "frequency_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "presence_penalty": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "step": 1}),
                "auto_unload": ("BOOLEAN", {"default": True, "tooltip": "Immediately release LLM VRAM (~16GB) after inference to avoid OOM for later models. Disable when chaining multiple nodes on the same model."}),
                "video_max_frames": ("INT", {"default": 8, "min": 1, "max": 32, "step": 1}),
                "audio_mode": (s.AUDIO_MODE_OPTIONS, {"default": "Local ASR transcription", "tooltip": "Local ASR: transcribes audio with Whisper large-v3 into subtitle text injected into prompt (works with all models). Native audio: sends audio as input_audio directly to backend (Qwen2.5-Omni etc.)."}),
                "whisper_device": (s.WHISPER_DEVICE_OPTIONS, {"default": "Auto (Intel XPU preferred)", "tooltip": "ASR device: Auto prefers idle Intel iGPU for the resident worker; GPU runs fp16 on CUDA (fastest, ~3GB VRAM); CPU fallback."}),
                "whisper_language": (s.WHISPER_LANGUAGE_OPTIONS, {"default": "Chinese (zh)", "tooltip": "ASR language: forcing zh for Chinese content reduces language-misdetection hallucination in long intros; Auto lets Whisper decide."}),
                # 放在最后：widgets_values 是按位置存的，插在中间会让老工作流的参数错位
                "output_style": (BSAI_OUTPUT_STYLES, {"default": "精简完整（推荐）", "tooltip": "输出风格：精简完整=只留可执行信息但条目一条不漏（长分镜/多段脚本首选）；极简要点=更狠的压缩；不加约束=沿用系统提示词原样。"}),
            },
            "optional": {
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "image_5": ("IMAGE",),
                "video_1": (IO.VIDEO,),
                "video_2": (IO.VIDEO,),
                "video_3": (IO.VIDEO,),
                "audio_1": (IO.AUDIO,),
                "audio_2": (IO.AUDIO,),
                "audio_3": (IO.AUDIO,),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    CATEGORY = "BSAI"

    def run(self, qwen_model, text, system_prompt, max_tokens, temperature, top_p, top_k, repeat_penalty, frequency_penalty, presence_penalty, seed, auto_unload, video_max_frames, audio_mode, whisper_device, whisper_language="Chinese (zh)", output_style="精简完整（推荐）", image_1=None, image_2=None, image_3=None, image_4=None, image_5=None, video_1=None, video_2=None, video_3=None, audio_1=None, audio_2=None, audio_3=None):
        # Legacy Chinese dropdown values → English (backward compat for old workflows)
        _audio_map = self.LEGACY_AUDIO_MODE
        _dev_map = self.LEGACY_WHISPER_DEVICE
        _lang_map = self.LEGACY_WHISPER_LANGUAGE
        audio_mode = _audio_map.get(audio_mode, audio_mode)
        whisper_device = _dev_map.get(whisper_device, whisper_device)
        whisper_language = _lang_map.get(whisper_language, whisper_language)

        llm = qwen_model

        if not hasattr(llm, 'create_chat_completion'):
            raise TypeError(f"Invalid model input: expected a Llama model object but got {type(llm).__name__}. Please check the workflow wiring and connect the 'qwen_model' input to the correct model loader output.")

        temp_dir = _bsai_get_temp_dir()
        _bsai_cleanup_old_temp_files(temp_dir)

        content_items = []

        # Process image inputs
        for idx, img_tensor in enumerate([image_1, image_2, image_3, image_4, image_5], 1):
            if img_tensor is not None:
                temp_path = temp_dir / f"img_{int(time.time()*1000)}_{idx}.jpg"
                saved = _bsai_save_tensor_as_image(img_tensor, temp_path)
                if saved:
                    content_items.append({"type": "image_url", "image_url": {"url": Path(saved).as_uri()}})

        # Process video inputs
        for idx, video_input in enumerate([video_1, video_2, video_3], 1):
            video_path = _bsai_confine_comfy_path(_bsai_get_video_path(video_input))
            if video_path:
                frames = _bsai_extract_video_frames(video_path, max_frames=int(video_max_frames))
                for fidx, frame in enumerate(frames):
                    temp_path = temp_dir / f"vid_{int(time.time()*1000)}_{idx}_f{fidx}.jpg"
                    img = Image.fromarray(frame)
                    img.save(temp_path, quality=95)
                    content_items.append({"type": "image_url", "image_url": {"url": Path(str(temp_path)).as_uri()}})

        # Process audio inputs: local Whisper ASR transcription (default) or
        # raw input_audio passthrough for native audio-modal (Omni) models.
        native_audio = str(audio_mode).startswith("Native")
        for idx, audio_in in enumerate([audio_1, audio_2, audio_3], 1):
            if audio_in is None:
                continue
            if native_audio:
                b64 = _bsai_comfy_audio_to_wav_b64(audio_in)
                if b64:
                    content_items.append({"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}})
            else:
                try:
                    # 客观元数据(时长/采样率)直接从 AUDIO tensor 测量, 防止 LLM 编造时长
                    _a_np, _a_sr = _bsai_comfy_audio_to_np(audio_in)
                    _dur = (len(_a_np) / float(_a_sr)) if (_a_np is not None and _a_sr) else 0.0
                    transcript = _bsai_whisper_transcribe(
                        audio_in, whisper_device, temp_dir,
                        language=_bsai_asr_lang_code(whisper_language))
                    if transcript:
                        _dur_str = f"{int(_dur // 60)}分{_dur % 60:.1f}秒" if _dur > 0 else "未知"
                        _meta = (f"[音频{idx} 元数据] 时长 {_dur_str} ({_dur:.1f}秒)"
                                 f" | 采样率 {int(_a_sr)}Hz | 本地 Whisper-large-v3 转写")
                        _rules = (
                            f"[音频{idx} ASR使用规则] 上述转写为机器自动生成，唱腔/混响可能造成错字漏句，仅供参考。"
                            f"① 涉及时长、CLIP/分镜数量的任何计算，必须以上方「时长」元数据为准，禁止自行推算或编造；"
                            f"② 歌名/歌手等身份信息只能依据转写文本中真实出现的歌词推断，且须引用转写原文佐证，"
                            f"无法确认时必须明确写「依据现有转写无法确认」，禁止凭记忆猜测或联想；"
                            f"③ 标注「（无人声）」或转写为空的段落是纯音乐/静音/间奏，不得为其虚构歌词。")
                        content_items.append({"type": "text", "text":
                                              f"{_meta}\n[音频{idx} 分段转写]\n{transcript}\n{_rules}"})
                except Exception as e:
                    import logging as _lg
                    _lg.warning(f"[BSAI] audio_{idx} ASR transcription failed: {e}")

        # Text prompt. Order matters for OpenAI-compatible vision engines (NInfer /
        # Strata / Nemotron): the main prompt text MUST come before the image_url
        # items. Media-first content makes some engines drop the image, so the model
        # answers as if the picture were blank.
        prompt_text = (text or "").strip()
        if not prompt_text and not content_items:
            raise ValueError("Input text and all image/video inputs cannot be empty at the same time.")
        if prompt_text:
            prompt_text = _bsai_style_user_hint(output_style, prompt_text)
            prompt_text = _bsai_style_prefix(output_style) + prompt_text
            content_items.insert(0, {"type": "text", "text": prompt_text})

        # All HTTP backends need local file:// image URLs converted to base64
        # data URLs (OpenAI-compatible servers cannot read local paths).
        # Text-only backends (Flint, Nemotron) cannot process images, so strip
        # image content items and keep only text to avoid server errors.
        _HTTP_BACKENDS = (_BSAI_StrataHTTPBackend, _BSAI_NInferHTTPBackend,
                          _BSAI_FlintHTTPBackend, _BSAI_NemotronHTTPBackend,
                          _BSAI_DeepSeekHTTPBackend, _BSAI_GlimmerHTTPBackend,
                     _BSAI_Hy4HTTPBackend, _BSAI_NemoChonkHTTPBackend)
        _TEXT_ONLY_BACKENDS = (_BSAI_FlintHTTPBackend, _BSAI_NemotronHTTPBackend)

        def _bsai_is_http_backend(model):
            # 本插件自家后端类走 isinstance；跨插件兼容 BSAI-MiniMAX-H3-Prompt 的
            # _BSAI_H3_HTTPBackend（不在本类元组内），用鸭子类型识别带管理器/路由
            # 属性的 HTTP 仿 Llama 对象，避免 file:// 图片漏转 data URI 被引擎拒收。
            if isinstance(model, _HTTP_BACKENDS):
                return True
            return hasattr(model, "_mgr") or hasattr(model, "engine")

        def _bsai_is_text_only_backend(model):
            if isinstance(model, _TEXT_ONLY_BACKENDS):
                return True
            return str(getattr(model, "engine", "")) in ("flint", "nemotron")

        if _bsai_is_http_backend(llm):
            import base64 as _b64
            text_only = _bsai_is_text_only_backend(llm)
            converted = []
            for item in content_items:
                if item.get("type") == "image_url":
                    if text_only:
                        # Flint / Nemotron are text-only: drop image inputs.
                        import logging
                        logging.warning("[BSAI] 当前后端为纯文本模型（Flint/Nemotron），图像输入已自动忽略。")
                        continue
                    url = item["image_url"]["url"]
                    if url.startswith("file://"):
                        try:
                            # Fix Windows file:///C:/... format: strip leading slash after file://
                            local = url[7:]
                            if local.startswith("/"):
                                local = local[1:]
                            with open(local, "rb") as _f:
                                b = _b64.b64encode(_f.read()).decode("ascii")
                            ext = os.path.splitext(local)[1].lower().lstrip(".")
                            mime = "jpeg" if ext in ("jpg", "jpeg") else ("png" if ext == "png" else "jpeg")
                            item = {"type": "image_url",
                                    "image_url": {"url": f"data:image/{mime};base64,{b}"}}
                        except Exception as e:
                            import logging
                            logging.warning(f"[BSAI] Failed to convert image to base64: {e}, url={url}")
                            continue
                converted.append(item)
            content_items = converted

        messages = []
        system_text = _bsai_apply_output_style(system_prompt, output_style)
        if system_text:
            messages.append({"role": "system", "content": system_text})

        messages.append({"role": "user", "content": content_items})

        try:
            max_tokens_val = int(max_tokens)
        except (TypeError, ValueError):
            raise TypeError(f"max_tokens must be an integer, but got {type(max_tokens).__name__}. Please check the workflow wiring.")

        try:
            top_k_val = int(top_k)
        except (TypeError, ValueError):
            raise TypeError(f"top_k must be an integer, but got {type(top_k).__name__}. Please check the workflow wiring.")

        params = {
            "max_tokens": max_tokens_val,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": top_k_val,
            "repeat_penalty": float(repeat_penalty),
            "frequency_penalty": float(frequency_penalty),
            "presence_penalty": float(presence_penalty),
            "seed": _bsai_normalize_seed(seed),
            "stream": False,
            "stop": ["</s>"],
        }

        _bsai_reset_llm_state(llm)
        try:
            out = _bsai_call_chat_completion(llm, messages=messages, params=params)
        except RuntimeError as e:
            if "Context Shift is explicitly disabled" in str(e):
                current_n_ctx = getattr(llm, "n_ctx", "unknown")
                raise RuntimeError(
                    "Context Shift is explicitly disabled by the C++ backend "
                    "(M-RoPE models do not support context sliding window).\n"
                    f"Current n_ctx = {current_n_ctx}, which cannot hold the full conversation.\n"
                    "Please increase 'context_length' in the BSAI_QwenModelLoader node:\n"
                    "  - text-only: 16384 recommended\n"
                    "  - with images/video: 32768 or higher recommended\n"
                    f"Original error: {e}"
                ) from e
            raise
        except ValueError as e:
            if "Media evaluation failed" in str(e):
                raise RuntimeError(
                    "Multimodal image encoding failed (Media evaluation failed).\n"
                    "Possible causes and solutions:\n"
                    "1. Input image resolution is too large - it is automatically limited to a max edge of 1536 px; if it still fails, downscale the source image manually.\n"
                    "2. The mmproj vision projector does not match the main model - make sure the matching mmproj is loaded.\n"
                    "   For example: the Qwen3.8-VL main model must pair with the Qwen3.8-VL mmproj.\n"
                    "3. Insufficient VRAM caused CLIP encoding to fail - try reducing the number of input images/video frames or restart ComfyUI.\n"
                    "4. The image file is corrupted or in an unusual format - check that the input image opens normally.\n"
                    f"Original error: {e}"
                ) from e
            raise

        try:
            text = out["choices"][0]["message"]["content"]
        except Exception:
            text = str(out)

        if not text:
            # 思考模型: max_tokens 在未闭合的思考块内耗尽时 content 为空,
            # 全部生成内容在 reasoning_content 中。
            try:
                reasoning = out["choices"][0]["message"].get("reasoning_content")
            except Exception:
                reasoning = None
            if reasoning:
                print("[BSAI] 警告: 模型把 max_tokens 全部用于思考, 正文为空, 已回退输出思考内容。"
                      "建议关闭 enable_thinking 或增大 max_tokens。")
                text = reasoning

        # Strata HTTP may return None; fall back to an empty string
        if text is None:
            text = ""

        if str(output_style or "").strip() in ("精简完整（推荐）", "极简要点"):
            text = _bsai_enforce_asset_index(text)

        if auto_unload:
            _bsai_release_llm_after_inference()

        return (text.lstrip().removeprefix(": ").strip(),)


class BSAI_QwenUnloadModel:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"any_input": ("*",)}}

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("any_output",)
    FUNCTION = "run"
    CATEGORY = "BSAI"

    def run(self, any_input):
        _bsai_release_llm_after_inference()
        return (any_input,)


# ---- BSAI VLP: exact video info endpoint (replaces unreliable RVFC fps guess) ----
try:
    from aiohttp import web as _aiohttp_web
    from server import PromptServer as _PromptServer

    @_PromptServer.instance.routes.get("/bsai_vlp/video_info")
    async def _bsai_vlp_video_info(request):
        fname = os.path.basename(request.query.get("filename", ""))
        subfolder = str(request.query.get("subfolder", "") or "").replace("\\", "/").strip("/")
        if not fname:
            return _aiohttp_web.json_response({"error": "no filename"}, status=400)
        try:
            base = os.path.realpath(folder_paths.get_input_directory())
            vpath = os.path.realpath(os.path.join(base, subfolder, fname))
            if os.path.commonpath([base, vpath]) != base:
                return _aiohttp_web.json_response({"error": "invalid path"}, status=400)
            cap = cv2.VideoCapture(vpath)
            if not cap.isOpened():
                return _aiohttp_web.json_response({"error": "cannot open"}, status=404)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if fps <= 0 or fps != fps:  # NaN check
                fps = 30.0
            return _aiohttp_web.json_response({
                "fps": float(fps), "total_frames": total,
                "width": w, "height": h,
                "duration": float(total) / float(fps),
            })
        except Exception as e:
            return _aiohttp_web.json_response({"error": str(e)}, status=500)
except Exception as _e:
    print(f"[BSAI_VLP] video_info route not registered: {_e}")


# ---- BSAI Step Schedule Config: one dropdown drives VedaSparse / Timesteps / EulerSampler ----
_RECIPE_4STEP = "4-step Preview (999,749,500,250 · shift 12/3 · keep 10%)"
_RECIPE_8STEP_V2 = "8-step V2 (999,874,749,624,500,375,250,125 · shift 10/3 · keep 20%)"
_RECIPE_STEP3 = "3-step TaoMate (999,750,500 · shift 12/3 · keep 100% Dense)"
_RECIPE_CUSTOM = "custom"
_RECIPE_LIST = (_RECIPE_4STEP, _RECIPE_8STEP_V2, _RECIPE_STEP3, _RECIPE_CUSTOM)

_RECIPE_LADDER = {
    _RECIPE_4STEP: "999,749,500,250",
    _RECIPE_8STEP_V2: "999,874,749,624,500,375,250,125",
    _RECIPE_STEP3: "999,750,500",
}
_RECIPE_SHIFT_V = {_RECIPE_4STEP: 12.0, _RECIPE_8STEP_V2: 10.0, _RECIPE_STEP3: 12.0}
_RECIPE_SHIFT_A = {_RECIPE_4STEP: 3.0, _RECIPE_8STEP_V2: 3.0, _RECIPE_STEP3: 3.0}
_RECIPE_KEEP = {_RECIPE_4STEP: 10.0, _RECIPE_8STEP_V2: 20.0, _RECIPE_STEP3: 100.0}


class BSAI_StepScheduleConfig(ComfyNodeABC):
    """Single step-schedule dropdown that feeds VedaSparse / Timesteps / EulerSampler.

    Right-click the 'recipe' widget on each FastH3 consumer node → Convert to Input,
    then wire from this node's 'recipe' output.
    """
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "recipe": (list(_RECIPE_LIST), {
                    "default": _RECIPE_8STEP_V2,
                    "tooltip": (
                        "One-click step-schedule preset. Changing it drives VedaSparse + Timesteps + EulerSampler together.\n\n"
                        "Must match the base model/LoRA:\n"
                        "• 8-step V2 -> base model fastvideo_fasth3_8step_v2_pruned_int8 (current default)\n"
                        "• 4-step Preview -> enable 4-step LoRA (DMAD/FlashGen/PDMD), strength=1.0\n"
                        "• 3-step TaoMate -> requires the 3-step TaoMate LoRA (not pre-wired)\n"
                        "Mismatched step counts produce blurry/noisy output."
                    ),
                }),
                "custom_ladder": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Used when recipe=custom, e.g. 999,749,500,250",
                }),
            },
        }

    RETURN_TYPES = (
        list(_RECIPE_LIST),
        "STRING", "FLOAT", "FLOAT", "FLOAT"
    )
    RETURN_NAMES = ("recipe", "ladder", "shift_video", "shift_audio", "keep_percent")
    FUNCTION = "run"
    CATEGORY = "BSAI"
    OUTPUT_NODE = False
    DESCRIPTION = "Single step-schedule config node: one dropdown drives the recipe parameter of VedaSparse / Timesteps / EulerSampler."

    def run(self, recipe, custom_ladder=""):
        ladder = _RECIPE_LADDER.get(recipe, custom_ladder or "999,749,500,250")
        sv = _RECIPE_SHIFT_V.get(recipe, 12.0)
        sa = _RECIPE_SHIFT_A.get(recipe, 3.0)
        keep = _RECIPE_KEEP.get(recipe, 20.0)
        print(f"[BSAI_StepScheduleConfig] recipe={recipe}", flush=True)
        print(f"  ladder={ladder}  shift_v={sv}  shift_a={sa}  keep={keep}%", flush=True)
        return (recipe, ladder, sv, sa, keep)


NODE_CLASS_MAPPINGS = {
    "BSAI_MultiplePathsInputPlus": BSAI_MultiplePathsInputPlus,
    "BSAI_VideoLoaderPlus": BSAI_VideoLoaderPlus,
    "MultiplePathsInputPlus": BSAI_MultiplePathsInputPlus,
    "VideoLoaderPlus": BSAI_VideoLoaderPlus,
    "BSAI_QwenModelLoader": BSAI_QwenModelLoader,
    "BSAI_QwenPromptInference": BSAI_QwenPromptInference,
    "BSAI_QwenMultimodalInference": BSAI_QwenMultimodalInference,
    "BSAI_QwenUnloadModel": BSAI_QwenUnloadModel,
    "BSAI_StepScheduleConfig": BSAI_StepScheduleConfig,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAI_MultiplePathsInputPlus": "BSAI Multiple Paths Input Plus",
    "BSAI_VideoLoaderPlus": "BSAI Video Loader Plus",
    "BSAI_QwenModelLoader": "BSAI Qwen Model Loader",
    "BSAI_QwenPromptInference": "BSAI Qwen Prompt Inference",
    "BSAI_QwenMultimodalInference": "BSAI Qwen Multimodal Inference",
    "BSAI_QwenUnloadModel": "BSAI Qwen Unload Model",
    "BSAI_StepScheduleConfig": "BSAI Step Schedule Config",
}
