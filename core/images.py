"""Pre-staged heavy-model Modal images — built ONCE so GPU jobs don't re-install per call and don't hit
the libnvrtc/CUDA version hell that failed the committee runs.

`mlip_image`: a known-good CUDA image for MLIP inference + phonons.
- Base: nvidia/cuda:*-devel (FULL CUDA toolkit incl. NVRTC → torch JIT/custom ops load, no libnvrtc error).
- torch cu121 + the sci/materials + phonon stack + matbench-discovery (editable) baked in.
- TORCH_HOME/HF_HOME/MBD_CACHE_DIR point at the /cache volume so model weights + data cache across jobs.

The agent selects it with run_on_cua_detached(..., image="mlip"). Model weights that aren't bundled are
downloaded once to /cache and reused (cache hit = free, fast).
"""
import modal

# full CUDA toolkit base (has nvrtc) -> the "libnvrtc runtime loader error" from the per-job installs
# cannot recur. add_python gives a clean 3.11 without fighting the base image's python.
mlip_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "wget")
    .pip_install("torch==2.4.1", "torchvision==0.19.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("numpy<2", "scipy", "pandas", "tqdm", "ase", "pymatgen", "spglib",
                 "phono3py==3.30.0", "phonopy>=2.35", "pymatviz",
                 "tace", "metatomic-torch", "metatrain", "metatensor-torch")
    .run_commands("git clone --depth 1 https://github.com/janosh/matbench-discovery.git /mbd || true",
                  "pip install -e /mbd || true")
    .env({"TORCH_HOME": "/cache/torch", "HF_HOME": "/cache/hf",
          "MBD_CACHE_DIR": "/cache/mbd", "MBD_AUTO_DOWNLOAD_FILES": "false"})
)
