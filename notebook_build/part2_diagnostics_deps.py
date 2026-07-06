def add(md, code):
    md(r'''
## 2. Dependency audit & hardware diagnostics

We probe (never auto-install) each dependency, then run a full GPU diagnostic. The pipeline **stops before full training** if the installed PyTorch build cannot drive the RTX 5090 (`sm_120`).
''')

    code(r'''
import importlib
import importlib.util

# (module_import_name, pip_name, required?)
DEPENDENCIES = [
    ("torch", "torch", True),
    ("torchvision", "torchvision", True),
    ("timm", "timm", True),
    ("pydicom", "pydicom", True),
    ("pylibjpeg", "pylibjpeg", False),
    ("pylibjpeg_libjpeg", "pylibjpeg-libjpeg", False),
    ("pylibjpeg_openjpeg", "pylibjpeg-openjpeg", False),
    ("pandas", "pandas", True),
    ("numpy", "numpy", True),
    ("sklearn", "scikit-learn", True),
    ("scipy", "scipy", True),
    ("matplotlib", "matplotlib", True),
    ("albumentations", "albumentations", False),
    ("cv2", "opencv-python-headless", False),
    ("captum", "captum", False),
    ("pytorch_grad_cam", "grad-cam", False),
    ("tqdm", "tqdm", True),
    ("psutil", "psutil", False),
    ("datasets", "datasets", False),
    ("pyarrow", "pyarrow", False),
    ("umap", "umap-learn", False),
    ("iterstrat", "iterative-stratification", False),
    ("openpyxl", "openpyxl", False),
    ("jinja2", "jinja2", False),
]

DEP_STATUS = {}
missing_required = []
for mod, pip_name, required in DEPENDENCIES:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "unknown")
        DEP_STATUS[pip_name] = {"installed": True, "version": ver, "required": required}
    except Exception as exc:  # noqa: BLE001 - report, do not crash on optional
        DEP_STATUS[pip_name] = {"installed": False, "version": None, "required": required,
                                "error": str(exc)}
        if required:
            missing_required.append(pip_name)

print(f"{'package':<28}{'installed':<12}{'version':<16}{'required'}")
print("-" * 66)
for pip_name, st in DEP_STATUS.items():
    print(f"{pip_name:<28}{str(st['installed']):<12}{str(st['version']):<16}{st['required']}")

# Feature flags used later to gate optional code paths.
HAS_ALBUMENTATIONS = DEP_STATUS["albumentations"]["installed"]
HAS_CV2 = DEP_STATUS["opencv-python-headless"]["installed"] or importlib.util.find_spec("cv2") is not None
HAS_GRADCAM = DEP_STATUS["grad-cam"]["installed"]
HAS_CAPTUM = DEP_STATUS["captum"]["installed"]
HAS_UMAP = DEP_STATUS["umap-learn"]["installed"]
HAS_DATASETS = DEP_STATUS["datasets"]["installed"]
HAS_PSUTIL = DEP_STATUS["psutil"]["installed"]
HAS_ITERSTRAT = DEP_STATUS["iterative-stratification"]["installed"]
HAS_PYDICOM = DEP_STATUS["pydicom"]["installed"]

if missing_required:
    raise ImportError(
        "Missing REQUIRED packages: " + ", ".join(missing_required) +
        "\nInstall them (see the commented setup cell) and re-run. "
        "Do NOT reinstall torch if it already supports your GPU."
    )
LOG.info("Dependency audit complete. Optional-missing is tolerated; required present.")
''')

    code(r'''
import torch

def bytes_to_gb(n: int) -> float:
    return round(n / (1024 ** 3), 2)


def hardware_diagnostics() -> dict:
    """Print the mandated torch/CUDA diagnostics and return a structured dict.

    Warns (and records) when: CUDA unavailable, CPU-only build, unsupported GPU
    architecture for the installed build, BF16 unavailable, or driver issues.
    """
    diag: dict[str, Any] = {}
    diag["torch_version"] = torch.__version__
    diag["torch_cuda_version"] = torch.version.cuda
    diag["cudnn_version"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    diag["cuda_available"] = bool(torch.cuda.is_available())
    diag["is_cpu_only_build"] = torch.version.cuda is None

    print("torch.__version__           :", diag["torch_version"])
    print("torch.version.cuda          :", diag["torch_cuda_version"])
    print("torch.backends.cudnn.version:", diag["cudnn_version"])
    print("torch.cuda.is_available()   :", diag["cuda_available"])

    warnings_list: list[str] = []

    if diag["is_cpu_only_build"]:
        warnings_list.append("A CPU-ONLY PyTorch build is installed (torch.version.cuda is None). "
                             "Full training on the RTX 5090 is not possible until a CUDA build is installed.")

    if not diag["cuda_available"]:
        warnings_list.append("CUDA is NOT available. The model would silently fall back to CPU. "
                             "Full training is disabled.")
        diag["gpu_name"] = None
        diag["capability"] = None
        diag["total_memory_gb"] = None
        diag["bf16_supported"] = False
        diag["arch_supported"] = False
    else:
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        total = torch.cuda.get_device_properties(0).total_memory
        diag["gpu_name"] = name
        diag["capability"] = f"{cap[0]}.{cap[1]}"
        diag["capability_tuple"] = list(cap)
        diag["total_memory_gb"] = bytes_to_gb(total)
        try:
            diag["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            diag["bf16_supported"] = False

        print("torch.cuda.get_device_name :", name)
        print("torch.cuda.get_device_capability:", cap)
        print("total_memory (GB)          :", diag["total_memory_gb"])
        print("torch.cuda.is_bf16_supported:", diag["bf16_supported"])

        # Does the installed build actually contain kernels for this compute capability?
        try:
            arch_list = torch.cuda.get_arch_list()
        except Exception:
            arch_list = []
        diag["arch_list"] = arch_list
        sm_tag = f"sm_{cap[0]}{cap[1]}"
        diag["gpu_sm_tag"] = sm_tag
        # sm_120 == RTX 5090 (Blackwell). Accept if the exact tag is present or a
        # newer/compatible tag is compiled in.
        arch_supported = any(sm_tag == a or a.replace("sm_", "") >= f"{cap[0]}{cap[1]}"
                             for a in arch_list) if arch_list else diag["cuda_available"]
        diag["arch_supported"] = bool(arch_supported)
        print("torch.cuda.get_arch_list() :", arch_list)
        if not arch_supported:
            warnings_list.append(
                f"Installed PyTorch build does not list {sm_tag} in its arch list {arch_list}. "
                f"The RTX 5090 (Blackwell, {sm_tag}) may not be supported -> kernel errors or CPU fallback. "
                "Install a torch build with sm_120 kernels (recent stable or nightly cu128)."
            )
        if not diag["bf16_supported"]:
            warnings_list.append("BF16 is unavailable on this device/build; FP16 mixed precision will be used instead.")

        # Live sanity op on the GPU.
        try:
            x = torch.randn(64, 64, device="cuda")
            y = (x @ x).sum().item()
            diag["cuda_matmul_ok"] = math.isfinite(y)
            print("CUDA sanity matmul ok      :", diag["cuda_matmul_ok"])
        except Exception as exc:  # noqa: BLE001
            diag["cuda_matmul_ok"] = False
            warnings_list.append(f"CUDA sanity op failed: {exc}. GPU likely unusable by this build.")

    diag["warnings"] = warnings_list
    for w in warnings_list:
        LOG.warning(w)
    return diag


DIAG = hardware_diagnostics()

# Choose device + amp dtype now that we know the hardware.
DEVICE = torch.device("cuda" if DIAG["cuda_available"] else "cpu")
if DIAG["cuda_available"] and DIAG.get("bf16_supported") and CFG.optim.prefer_bf16:
    AMP_DTYPE = torch.bfloat16
elif DIAG["cuda_available"]:
    AMP_DTYPE = torch.float16
else:
    AMP_DTYPE = torch.float32
USE_AMP = CFG.optim.use_amp and DIAG["cuda_available"]
PIN_MEMORY = bool(DIAG["cuda_available"])
print(f"\nDEVICE={DEVICE}  AMP_DTYPE={AMP_DTYPE}  USE_AMP={USE_AMP}  PIN_MEMORY={PIN_MEMORY}")

# Hard gate: never *start full training* on an unsupported GPU. (Smoke may still run on CPU.)
FULL_TRAINING_GPU_OK = bool(DIAG["cuda_available"] and DIAG.get("arch_supported")
                            and DIAG.get("cuda_matmul_ok", False))
if RUN_MODE == "full" and not FULL_TRAINING_GPU_OK:
    raise RuntimeError(
        "Refusing to start FULL training: GPU diagnostics failed "
        f"(cuda_available={DIAG['cuda_available']}, arch_supported={DIAG.get('arch_supported')}). "
        "Resolve the PyTorch/CUDA build first. See DIAG['warnings']."
    )
''')

    code(r'''
def get_git_commit() -> Optional[str]:
    """Return the current git commit hash if this notebook lives in a repo, else None."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def process_ram_gb() -> Optional[float]:
    """Approximate resident memory of this process in GB (psutil optional)."""
    if HAS_PSUTIL:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3), 2)
    return None


def peak_vram_gb() -> Optional[float]:
    if DIAG["cuda_available"]:
        return bytes_to_gb(torch.cuda.max_memory_allocated())
    return None


ENV_INFO = {
    "python_version": platform.python_version(),
    "os": f"{platform.system()} {platform.release()}",
    "platform": platform.platform(),
    "torch": torch.__version__,
    "torchvision": DEP_STATUS["torchvision"]["version"],
    "timm": DEP_STATUS["timm"]["version"],
    "cuda_runtime": torch.version.cuda,
    "cudnn": DIAG["cudnn_version"],
    "gpu_name": DIAG.get("gpu_name"),
    "capability": DIAG.get("capability"),
    "git_commit": get_git_commit(),
    "seed": CFG.seed,
    "dependency_versions": {k: v.get("version") for k, v in DEP_STATUS.items()},
}
with open(OUTPUT_SUBDIRS["reports"] / "environment_info.json", "w", encoding="utf-8") as f:
    json.dump(ENV_INFO, f, indent=2, default=str)
LOG.info("Wrote environment_info.json")
print(json.dumps({k: ENV_INFO[k] for k in ("python_version", "os", "torch", "cuda_runtime", "gpu_name", "git_commit")}, indent=2))
''')
