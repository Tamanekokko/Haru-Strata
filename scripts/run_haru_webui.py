#!/usr/bin/env python3
"""Official Haru React WebUI served over zero-PyTorch C++/CUDA libstrata_haru_standalone.so."""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import dataclasses
import inspect
import json
import logging
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

try:
    import numpy as np
except ImportError:  # allow --help without third-party packages installed
    np = None
try:
    from aiohttp import web
except ImportError:
    web = None

if __package__:
    from .haru_sampling_ui import SAMPLING_FIELDS, apply_request_sampling, build_app_with_sampling, validate_sampling
else:
    from haru_sampling_ui import SAMPLING_FIELDS, apply_request_sampling, build_app_with_sampling, validate_sampling


def _default_lib_path() -> str:
    env_lib = os.environ.get("STRATA_HARU_LIB")
    if env_lib:
        return env_lib
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        "Strata/build/libstrata_haru_standalone.so",
        "Strata/build-hip/libstrata_haru_standalone.so",
        "build/libstrata_haru_standalone.so",
        "build-hip/libstrata_haru_standalone.so",
        "engine/build/libstrata_haru_standalone.so",
    ):
        p = repo_root / rel
        if p.is_file():
            return str(p)
    return str(repo_root / "Strata/build/libstrata_haru_standalone.so")


def _install_zero_torch_shims() -> None:
    """Keep official haru.server / haru.audio / haru.playout without ever importing torch."""
    mod_session = types.ModuleType("haru.session")

    @dataclasses.dataclass
    class Frame:
        audio: np.ndarray
        token: int
        text: str
        index: int
        seconds: float
        done: bool = False

    class DuplexConfig:
        pass

    class DuplexSession:
        pass

    mod_session.Frame = Frame
    mod_session.DuplexConfig = DuplexConfig
    mod_session.DuplexSession = DuplexSession
    sys.modules["haru.session"] = mod_session

    mod_models = types.ModuleType("haru.models")
    mod_models.__path__ = []
    mod_models.HaruModel = object
    mod_models.load_model = None
    mod_loaders = types.ModuleType("haru.models.loaders")
    mod_loaders.DEFAULT_REPO = "higurashi-ai/Haru-4B"
    sys.modules["haru.models"] = mod_models
    sys.modules["haru.models.loaders"] = mod_loaders

    mod_prompt = types.ModuleType("haru.prompt")

    def card_templates():
        path = resources.files("haru") / "assets" / "card_templates.json"
        return json.loads(path.read_text(encoding="utf-8"))

    mod_prompt.card_templates = card_templates
    sys.modules["haru.prompt"] = mod_prompt


def _init_haru_imports():
    _install_zero_torch_shims()
    from haru.backends import SessionSettings  # noqa: E402
    from haru.server import DemoServer, ServerOptions  # noqa: E402
    from haru.session import Frame  # noqa: E402

    assert "torch" not in sys.modules, "PyTorch must not be imported!"
    return SessionSettings, DemoServer, ServerOptions, Frame


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("haru.oss_webui")

FRAME_SAMPLES = 3200


def _is_hip_library(path: str) -> bool:
    """Return True when the shared library links against AMD HIP (libamdhip64)."""
    try:
        with open(path, "rb") as f:
            return b"libamdhip64" in f.read(4 * 1024 * 1024)
    except OSError:
        return False


def _preload_rocm_libs() -> None:
    """Preload ROCm/HIP shared libraries from a single install before dlopen to avoid distro/user-ROCm mixing."""
    candidates = []
    for env_key in ("ROCM_PATH", "HIP_PATH"):
        v = os.environ.get(env_key)
        if v:
            candidates.append(Path(v) / "lib")
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    for entry in ld_path.split(":"):
        if entry:
            candidates.append(Path(entry))
    home = Path.home()
    for p in sorted(home.glob("rocm-*/install/lib"), reverse=True):
        candidates.append(p)
    candidates.append(Path("/opt/rocm/lib"))
    for lib_dir in candidates:
        if not (lib_dir / "libamdhip64.so").is_file():
            continue
        for soname in (
            "libhsa-runtime64.so",
            "libamd_comgr.so",
            "libamdhip64.so",
            "librocblas.so",
            "libhipblaslt.so",
            "libhipblas.so",
        ):
            so = lib_dir / soname
            if so.is_file():
                try:
                    ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
        break


class _StandaloneLib:
    def __init__(self, path: str):
        if _is_hip_library(path):
            _preload_rocm_libs()
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            _preload_rocm_libs()
            lib = ctypes.CDLL(path)
        lib.strata_haru_standalone_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_char_p, ctypes.c_int,
        ]
        lib.strata_haru_standalone_create.restype = ctypes.c_void_p

        lib.strata_haru_standalone_destroy.argtypes = [ctypes.c_void_p]
        lib.strata_haru_standalone_destroy.restype = None

        lib.strata_haru_standalone_start.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.c_int, ctypes.c_int64, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float,
            ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p, ctypes.c_int,
        ]
        lib.strata_haru_standalone_start.restype = ctypes.c_int
        self.start_with_eop_bias = getattr(lib, "strata_haru_standalone_start_with_eop_bias", None)
        if self.start_with_eop_bias is not None:
            self.start_with_eop_bias.argtypes = [*lib.strata_haru_standalone_start.argtypes, ctypes.c_float]
            self.start_with_eop_bias.restype = ctypes.c_int

        lib.strata_haru_standalone_step.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p, ctypes.c_int,
        ]
        lib.strata_haru_standalone_step.restype = ctypes.c_int
        self.lib = lib


class StrataStandaloneConversation:
    def __init__(self, backend: "StrataStandaloneBackend", settings, frame_cls):
        self._backend = backend
        self._settings = settings
        self._frame_cls = frame_cls
        self._index = 0
        self._gen = 0
        self._closed = False

    def _start_sync(self):
        # Issue #42: guard against orphaned start tasks after browser reload / cancel.
        if self._closed or self._backend._handle is None:
            return self._frame_cls(
                audio=np.zeros(FRAME_SAMPLES, dtype=np.float32),
                token=0,
                text="",
                index=0,
                seconds=0.0,
                done=True,
            )
        self._backend._active_gen += 1
        self._gen = self._backend._active_gen
        s = self._settings
        ref = None
        ref_len = 0
        if s.reference is not None and len(s.reference) > 0:
            ref = np.ascontiguousarray(s.reference, dtype=np.float32).reshape(-1)
            ref_len = len(ref)
        ref_ptr = ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if ref is not None else ctypes.POINTER(ctypes.c_float)()
        out_audio = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        out_text = ctypes.create_string_buffer(4096)
        out_tok = ctypes.c_int(0)
        out_done = ctypes.c_int(0)
        out_sec = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(1024)
        seed = (int(s.seed) & 0x7FFFFFFFFFFFFFFF) if s.seed is not None else -1
        safe_prompt = (s.system_prompt or "").replace("\x00", "")
        eop_bias = float(getattr(s, "eop_bias", 0.0))
        lib = self._backend._lib
        start = lib.start_with_eop_bias
        tail = (eop_bias,)
        if start is None:
            if eop_bias:
                raise RuntimeError("Speech onset bias requires rebuilding libstrata_haru_standalone")
            start = lib.lib.strata_haru_standalone_start
            tail = ()
        logger.info("Starting Haru with temperature=%.4g top_k=%d top_p=%.4g eop_bias=%.4g",
                    s.temperature, s.top_k, s.top_p, eop_bias)
        rc = start(
            self._backend._handle,
            safe_prompt.encode("utf-8"),
            ref_ptr, ref_len,
            1 if s.speak_first else 0,
            seed,
            float(s.guidance_scale),
            float(s.temperature),
            int(s.top_k),
            float(s.top_p),
            out_audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_text, len(out_text),
            ctypes.byref(out_tok), ctypes.byref(out_done), ctypes.byref(out_sec),
            err, len(err),
            *tail,
        )
        if rc != 0:
            raise RuntimeError(f"strata_haru_standalone_start failed: {err.value.decode('utf-8', 'replace')}")
        self._index = 1
        return self._frame_cls(
            audio=out_audio,
            token=int(out_tok.value),
            text=out_text.value.decode("utf-8", "replace"),
            index=0,
            seconds=float(out_sec.value),
            done=bool(out_done.value) or (self._index >= self._settings.max_frames),
        )

    def _step_sync(self, user_audio: np.ndarray):
        if self._closed or self._gen != self._backend._active_gen or self._backend._handle is None:
            return self._frame_cls(
                audio=np.zeros(FRAME_SAMPLES, dtype=np.float32),
                token=0,
                text="",
                index=self._index,
                seconds=0.0,
                done=True,
            )
        u = np.ascontiguousarray(user_audio, dtype=np.float32).reshape(-1)
        if len(u) < FRAME_SAMPLES:
            u = np.pad(u, (0, FRAME_SAMPLES - len(u)))
        elif len(u) > FRAME_SAMPLES:
            u = u[:FRAME_SAMPLES]
        out_audio = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        out_text = ctypes.create_string_buffer(4096)
        out_tok = ctypes.c_int(0)
        out_done = ctypes.c_int(0)
        out_sec = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(1024)
        rc = self._backend._lib.lib.strata_haru_standalone_step(
            self._backend._handle,
            u.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_text, len(out_text),
            ctypes.byref(out_tok), ctypes.byref(out_done), ctypes.byref(out_sec),
            err, len(err),
        )
        if rc != 0:
            raise RuntimeError(f"strata_haru_standalone_step failed: {err.value.decode('utf-8', 'replace')}")
        idx = self._index
        self._index += 1
        return self._frame_cls(
            audio=out_audio,
            token=int(out_tok.value),
            text=out_text.value.decode("utf-8", "replace"),
            index=idx,
            seconds=float(out_sec.value),
            done=bool(out_done.value) or (self._index >= self._settings.max_frames),
        )

    async def start(self):
        return await self._backend.run(self._start_sync)

    async def step(self, user_audio: np.ndarray):
        return await self._backend.run(self._step_sync, user_audio)

    async def close(self) -> None:
        self._closed = True


class StrataStandaloneBackend:
    def __init__(self, lib_path: str, model_dir: str, quant: str, device: int, peer: int,
                 threads: int, context: int, lm_head_int8: bool, host_topk: int, reserve_gib: float,
                 frame_cls, require_eop_bias: bool = False):
        self._lib_path = lib_path
        self._model_dir = model_dir
        self._quant = quant
        self._device = device
        self._peer = peer
        self._threads = threads
        self._context = context
        self._lm_head_int8 = lm_head_int8
        self._host_topk = host_topk
        self._reserve_gib = reserve_gib
        self._frame_cls = frame_cls
        self._require_eop_bias = require_eop_bias
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="strata-haru")
        self._lib: _StandaloneLib | None = None
        self._handle: int | None = None
        self._active_gen: int = 0

    async def run(self, fn, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._worker, fn, *args)

    def _load_sync(self) -> None:
        self._lib = _StandaloneLib(self._lib_path)
        if self._require_eop_bias and self._lib.start_with_eop_bias is None:
            raise RuntimeError("Speech onset bias (--eop-bias) requires rebuilding libstrata_haru_standalone.so")
        err = ctypes.create_string_buffer(1024)
        handle = self._lib.lib.strata_haru_standalone_create(
            self._model_dir.encode("utf-8"),
            self._quant.encode("utf-8"),
            self._device,
            self._peer,
            self._threads,
            self._context,
            1 if self._lm_head_int8 else 0,
            self._host_topk,
            float(self._reserve_gib),
            err, len(err),
        )
        if not handle:
            raise RuntimeError(f"strata_haru_standalone_create failed: {err.value.decode('utf-8', 'replace')}")
        self._handle = handle

    async def load(self) -> None:
        await self.run(self._load_sync)

    def ready(self) -> bool:
        return self._handle is not None

    def close_sync(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is not None and self._lib is not None:
            try:
                self._lib.lib.strata_haru_standalone_destroy(handle)
            except Exception:
                logger.exception("strata_haru_standalone_destroy failed")

    async def open(self, settings) -> StrataStandaloneConversation:
        return StrataStandaloneConversation(self, apply_request_sampling(settings), self._frame_cls)


def _install_server_safety_wrappers(server) -> None:
    """Guard upstream DemoServer against absolute-path asset traversal and CancelledError slot leaks."""
    import contextvars

    # 1) Guard DemoServer.handle_asset against /assets//etc/passwd absolute-path bypass
    if hasattr(server, "handle_asset") and hasattr(server, "static_dir"):
        orig_handle_asset = server.handle_asset

        async def _safe_handle_asset(request: web.Request) -> web.StreamResponse:
            name = request.match_info.get("name", "")
            p = Path(name)
            if not name or p.is_absolute() or ".." in p.parts:
                raise web.HTTPNotFound()
            base = (Path(server.static_dir) / "assets").resolve()
            try:
                target = (base / p).resolve()
                if not target.is_relative_to(base):
                    raise web.HTTPNotFound()
            except ValueError:
                raise web.HTTPNotFound()
            return await orig_handle_asset(request)

        server.handle_asset = _safe_handle_asset

    # 2) Guard DemoServer.handle_webrtc_offer against asyncio.CancelledError leaking self.slots
    if hasattr(server, "handle_webrtc_offer") and hasattr(server, "slots"):
        offer_held: contextvars.ContextVar[list[bool] | None] = contextvars.ContextVar(
            "haru_offer_slot_held", default=None
        )
        orig_slots = server.slots

        class _TrackedSemaphore:
            def __init__(self, inner):
                self._inner = inner

            async def acquire(self):
                res = await self._inner.acquire()
                flag = offer_held.get()
                if flag is not None:
                    flag[0] = True
                return res

            def release(self):
                flag = offer_held.get()
                if flag is not None:
                    flag[0] = False
                return self._inner.release()

            async def __aenter__(self):
                await self.acquire()
                return None

            async def __aexit__(self, exc_type, exc, tb):
                self.release()
                return False

            def __getattr__(self, item):
                return getattr(self._inner, item)

        server.slots = _TrackedSemaphore(orig_slots)
        orig_offer = server.handle_webrtc_offer

        async def _safe_handle_webrtc_offer(request: web.Request) -> web.Response:
            flag = [False]
            tok = offer_held.set(flag)
            try:
                return await orig_offer(request)
            except asyncio.CancelledError:
                if flag[0]:
                    flag[0] = False
                    server.slots.release()
                raise
            finally:
                offer_held.reset(tok)

        server.handle_webrtc_offer = _safe_handle_webrtc_offer


def _apply_engine_env_flags(args: argparse.Namespace) -> None:
    """Translate explicit engine CLI flags to Strata environment variables before loading."""
    if args.kv is not None:
        os.environ["STRATA_HARU_KV_Q8"] = "1" if args.kv == "int8" else "0"
    if args.host_mmap is not None:
        if args.host_mmap == "auto":
            os.environ.pop("STRATA_HOST_MMAP", None)
        else:
            os.environ["STRATA_HOST_MMAP"] = "1" if args.host_mmap == "on" else "0"
    if args.stream_prefill is not None:
        if args.stream_prefill == "auto":
            os.environ.pop("STRATA_HARU_MAIN_STREAM_PF", None)
        else:
            os.environ["STRATA_HARU_MAIN_STREAM_PF"] = "1" if args.stream_prefill == "on" else "0"
    if getattr(args, "allow_oom", False):
        os.environ["STRATA_ALLOW_OOM"] = "1"
    if getattr(args, "max_vram", None) is not None:
        os.environ["STRATA_HARU_MAX_VRAM_GIB"] = f"{args.max_vram:g}"
    if getattr(args, "peer_max_vram", None) is not None:
        os.environ["STRATA_HARU_PEER_MAX_VRAM_GIB"] = f"{args.peer_max_vram:g}"
    if getattr(args, "gpu_layers", None) is not None:
        os.environ["STRATA_HARU_GPU_LAYERS"] = str(args.gpu_layers)
    if getattr(args, "dense_q5", False):
        os.environ["STRATA_Q36_DENSE_Q8"] = "q5"
    elif getattr(args, "dense_q8", None) is not None:
        os.environ["STRATA_Q36_DENSE_Q8"] = "0" if args.dense_q8 == "off" else ("1" if args.dense_q8 == "all" else args.dense_q8)
    if getattr(args, "lazy_embed", None) is not None:
        os.environ["STRATA_HARU_LAZY_EMBED"] = "1" if args.lazy_embed else "0"


def main() -> None:
    examples = (
        "examples:\n"
        "  # Single GPU (localhost, WebSocket)\n"
        "  python3 scripts/run_haru_webui.py \\\n"
        "    --model-dir ./Haru-122B-A10B-Preview-GGUF \\\n"
        "    --haru-pkg ./Haru/haru \\\n"
        "    --device 0 --peer -1 --network-profile local --webrtc off\n"
        "\n"
        "  # Dual GPU (P2P or non-P2P) with INT8 KV cache\n"
        "  python3 scripts/run_haru_webui.py \\\n"
        "    --model-dir ./Haru-122B-A10B-Preview-GGUF \\\n"
        "    --haru-pkg ./Haru/haru \\\n"
        "    --device 0 --peer 1 --kv int8 --network-profile local --webrtc off\n"
        "\n"
        "environment variables (CLI flags take precedence when passed):\n"
        "  HARU_MODEL_DIR             Default for --model-dir\n"
        "  HARU_PKG_DIR               Default for --haru-pkg\n"
        "  STRATA_HARU_KV_Q8=1        INT8 KV cache (same as --kv int8)\n"
        "  STRATA_Q36_DENSE_Q8=1      Quantize LM dense weights to Q8_0 (same as --dense-q8; saves ~4 GiB VRAM)\n"
        "  STRATA_ALLOW_OOM=1         DANGEROUS: bypass host RAM headroom check (same as --allow-oom)\n"
        "  STRATA_HOST_MMAP=0/1       Host experts in RAM arena (0, default) or explicit direct-mmap (1)\n"
        "  STRATA_HARU_MAIN_STREAM_PF=0/1  Single-GPU streaming prefill (same as --stream-prefill)\n"
        "  STRATA_HARU_GPU_LAYERS=N   Override number of MoE layers placed on GPU(s) (same as --gpu-layers)\n"
        "  STRATA_HARU_MAX_VRAM_GIB=G Cap primary GPU VRAM in GiB (same as --max-vram)\n"
        "  STRATA_HARU_PEER_MAX_VRAM_GIB=G Cap peer GPU VRAM in GiB (same as --peer-max-vram)\n"
        "  HARU_NO_PROMPT_CACHE=1     Disable prompt KV/GDN snapshot caching"
    )
    p = argparse.ArgumentParser(
        description="Official Haru React WebUI over zero-PyTorch libstrata_haru_standalone.so.",
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    paths = p.add_argument_group("model & paths")
    paths.add_argument("--model-dir", default=os.environ.get("HARU_MODEL_DIR", ""),
                       required=not bool(os.environ.get("HARU_MODEL_DIR")),
                       help="Directory containing config.json, codec.safetensors, tokenizer.json, and <quant>/ (env: HARU_MODEL_DIR)")
    paths.add_argument("--quant", default="NVFP4",
                       help="Quantization directory under --model-dir (default: NVFP4; only NVFP4 is officially supported in this release)")
    paths.add_argument("--lib", default=_default_lib_path(),
                       help="Path to libstrata_haru_standalone.so (default: auto-detected under ./Strata/build)")
    paths.add_argument("--haru-pkg", default=os.environ.get("HARU_PKG_DIR", ""),
                       help="Optional path to official Haru python package root added to sys.path (env: HARU_PKG_DIR)")

    eng = p.add_argument_group("Strata engine (CUDA / CPU offload)")
    eng.add_argument("--device", type=int, default=0,
                     help="Primary CUDA GPU index, or -1 for auto (default: 0)")
    eng.add_argument("--peer", type=int, default=-1,
                     help="Peer CUDA GPU index: -1 single GPU (default), -2 auto 2GPU (P2P or host-staged), >=0 explicit GPU")
    eng.add_argument("--threads", type=int, default=0,
                     help="CPU worker threads for host-resident MoE layers; 0 selects physical cores - 1 (default: 0)")
    eng.add_argument("--context", type=int, default=32768,
                     help="Maximum context length in frames (default: 32768)")
    eng.add_argument("--kv", choices=["fp16", "int8"], default=None,
                     help="Attention KV cache format: fp16 (default) or int8 (~half KV VRAM; sets STRATA_HARU_KV_Q8)")
    eng.add_argument("--dense-q8", nargs="?", const="all", choices=["off", "all", "q5", "safe", "shexp"], default=None,
                     help="Quantize LM dense weights to Q8_0 (or q5) to save ~4-5.6 GiB VRAM (flag alone = all; sets STRATA_Q36_DENSE_Q8)")
    eng.add_argument("--dense-q5", action="store_true",
                     help="Quantize LM dense weights to Q5_0 (saves ~5.6 GiB VRAM; recommended for 1x 16GB RX 9060 XT)")
    eng.add_argument("--lazy-embed", action=argparse.BooleanOptionalAction, default=None,
                     help="On-demand mmapped token embedding lookup (saves ~1.4 GiB RAM, bit-identical; auto-enabled on 1-GPU)")
    eng.add_argument("--lm-head-int8", action=argparse.BooleanOptionalAction, default=True,
                     help="Quantize lm_head to INT8 to save ~0.7 GiB VRAM (default: enabled; use --no-lm-head-int8 for FP16)")
    eng.add_argument("--host-topk", type=int, default=0,
                     help="Active experts per token on host-only layers, 1..8 (default: 0 = full top-8; e.g. 6 speeds up CPU offload)")
    eng.add_argument("--reserve-gib", type=float, default=0.5,
                     help="VRAM kept free on the primary GPU for runtime workspaces in GiB (default: 0.5)")
    eng.add_argument("--max-vram", type=float, default=None,
                     help="Optional VRAM cap for the primary GPU in GiB (default: auto / full free VRAM; sets STRATA_HARU_MAX_VRAM_GIB)")
    eng.add_argument("--peer-max-vram", type=float, default=None,
                     help="Optional VRAM cap for the peer GPU in GiB (default: auto / full free VRAM; sets STRATA_HARU_PEER_MAX_VRAM_GIB)")
    eng.add_argument("--gpu-layers", type=int, default=None,
                     help="Optional maximum number of MoE layers placed on GPU(s); remaining layers run on CPU RAM (default: auto; sets STRATA_HARU_GPU_LAYERS)")
    eng.add_argument("--host-mmap", choices=["off", "on", "auto"], default=None,
                     help="Host expert storage: off = RAM arena (default; SSD streaming is disabled), on = explicit direct-mmap")
    eng.add_argument("--allow-oom", action="store_true",
                     help="DANGEROUS: bypass host RAM headroom safety check and force startup at OOM/swap risk (sets STRATA_ALLOW_OOM=1)")
    eng.add_argument("--stream-prefill", choices=["auto", "on", "off"], default=None,
                     help="Single-GPU streaming prefill for host MoE layers: auto (RAM arena & T>=256), on, or off")

    samp = p.add_argument_group("sampling (defaults for new conversations; also editable in WebUI)")
    samp.add_argument("--temperature", type=float,
                      help="Text sampling temperature (default: 0.7; 0 selects the most likely token)")
    samp.add_argument("--top-k", type=int,
                      help="Maximum candidate text tokens per frame (default: 25; 0 includes all tokens)")
    samp.add_argument("--top-p", type=float,
                      help="Text sampling probability cutoff, in (0, 1] (default: 1)")
    samp.add_argument("--seed", type=int,
                      help="Fixed sampling seed for each conversation (default: random)")
    samp.add_argument("--eop-bias", type=float,
                      help="Speech onset bias from -5 to 5; positive encourages Haru to speak during pauses (default: 0)")

    srv = p.add_argument_group("server & transport")
    srv.add_argument("--host", default="127.0.0.1",
                     help="Address to listen on (default: 127.0.0.1; use 0.0.0.0 for all interfaces)")
    srv.add_argument("--port", type=int, default=8998,
                     help="HTTP/WebSocket port to listen on (default: 8998)")
    srv.add_argument("--language", default="ja",
                     help="Default UI language preselected on first visit (default: ja)")
    srv.add_argument("--time-limit", type=int, default=7200,
                     help="Maximum conversation length in seconds (default: 7200)")
    srv.add_argument("--network-profile", default="internet", choices=["local", "internet"],
                     help="Buffering profile between browser and server (default: internet, matching official Haru; use local for same-machine loopback)")
    srv.add_argument("--webrtc", default="auto", choices=["auto", "on", "off"],
                     help="WebRTC low-latency Opus transport via official haru.webrtc (default: auto; use 'on' for LAN/localhost WebRTC, 'off' for WebSocket only)")
    srv.add_argument("--ice-servers-file", default=None,
                     help="Optional JSON file of RTCIceServer entries for WebRTC")
    srv.add_argument("--playout-start-ms", type=float, default=None,
                     help="Optional override for client playout start buffer in ms (default: from --network-profile)")
    srv.add_argument("--catchup-target-ms", type=float, default=None,
                     help="Optional override for client catchup target in ms (default: from --network-profile)")
    args = p.parse_args()

    sampling = {key: getattr(args, key) for key in SAMPLING_FIELDS if getattr(args, key) is not None}
    try:
        validate_sampling(sampling)
    except ValueError as exc:
        p.error(str(exc))
    if args.host_topk < 0 or args.host_topk > 8:
        p.error("--host-topk must be between 0 and 8")
    if args.context < 64:
        p.error("--context must be >= 64")
    if args.threads < 0:
        p.error("--threads must be >= 0")
    if args.max_vram is not None and not (args.max_vram > 0.0 and args.max_vram < float("inf")):
        p.error("--max-vram must be a positive finite number")
    if args.peer_max_vram is not None and not (args.peer_max_vram > 0.0 and args.peer_max_vram < float("inf")):
        p.error("--peer-max-vram must be a positive finite number")
    if args.gpu_layers is not None and args.gpu_layers < 0:
        p.error("--gpu-layers must be >= 0")

    _apply_engine_env_flags(args)

    missing_deps = [name for name, mod in (("numpy", np), ("aiohttp", web)) if mod is None]
    if missing_deps:
        p.error(
            f"missing Python package(s): {', '.join(missing_deps)}. "
            'Install them with: pip install "aiohttp>=3.10,<4" numpy "sphn>=0.2,<0.3" soundfile scipy'
        )

    if args.haru_pkg:
        sys.path.insert(0, args.haru_pkg)

    SessionSettings, DemoServer, ServerOptions, Frame = _init_haru_imports()

    # Filter optional ServerOptions kwargs by signature so both official
    # higurashi-ai/Haru haru-speech-v0.2.0 and extended local builds work cleanly without TypeError.
    raw_opts = {
        "default_language": args.language,
        "time_limit_seconds": args.time_limit,
        "network_profile": args.network_profile,
        "webrtc": args.webrtc,
        "ice_servers_file": args.ice_servers_file,
    }
    if args.playout_start_ms is not None:
        raw_opts["playout_start_ms"] = args.playout_start_ms
    if args.catchup_target_ms is not None:
        raw_opts["catchup_target_ms"] = args.catchup_target_ms
    valid_params = set(inspect.signature(ServerOptions).parameters.keys())
    # The official server copies temperature, top_k and seed to SessionSettings.
    # The remaining settings are applied by the session adapter.
    raw_opts.update({key: value for key, value in sampling.items()
                     if key in valid_params and key in ("temperature", "top_k", "seed")})
    backend = StrataStandaloneBackend(
        lib_path=args.lib, model_dir=args.model_dir, quant=args.quant,
        device=args.device, peer=args.peer, threads=args.threads, context=args.context,
        lm_head_int8=args.lm_head_int8, host_topk=args.host_topk, reserve_gib=args.reserve_gib,
        frame_cls=Frame, require_eop_bias=bool(args.eop_bias),
    )
    dropped = [k for k in raw_opts if k not in valid_params]
    if dropped:
        logger.warning("Ignoring unsupported ServerOptions parameters for this haru build: %s", ", ".join(dropped))
    opts = ServerOptions(**{k: v for k, v in raw_opts.items() if k in valid_params})
    server = DemoServer(backend, opts)
    _install_server_safety_wrappers(server)
    session_defaults = SessionSettings()
    defaults = {key: getattr(opts, key, getattr(session_defaults, key, 0.0)) for key in SAMPLING_FIELDS}
    startup_overrides = {key: value for key, value in sampling.items() if key not in raw_opts}
    app = build_app_with_sampling(
        server, {**defaults, **sampling}, startup_overrides, args.language, SessionSettings,
        startup_network_profile=args.network_profile,
    )

    async def _on_cleanup(_app: web.Application) -> None:
        # Issue #42 / #67: always serialize destroy on the worker thread and wait for active
        # CUDA/GGUF calls to finish before process teardown without dropping close_sync.
        fut = backend._worker.submit(backend.close_sync)
        try:
            await asyncio.wait_for(asyncio.wrap_future(fut), timeout=30.0)
        except asyncio.TimeoutError:
            logger.warning("backend cleanup timed out after 30s; waiting for worker to finish close_sync")
        except Exception:
            logger.exception("backend cleanup interrupted")
        finally:
            backend._worker.shutdown(wait=True, cancel_futures=False)

    app.on_cleanup.append(_on_cleanup)
    logger.info("Serving official React WebUI (ZERO PyTorch GPU) on http://%s:%d", args.host, args.port)
    web.run_app(app, host=args.host, port=args.port, print=None, shutdown_timeout=5.0)


if __name__ == "__main__":
    main()
