"""CUA-PoET: run PoET (the record-holder, MSA-conditioned) on a CUA Modal H100.

Least-time validation: build PoET's finicky env (py3.9 / torch2.0+cu118 / pinned flash-attn wheel),
download the weights to the cua-cache volume, and run PoET's OWN bundled BLAT example with --debug
(1/15 ensemble) — proving PoET runs on our CUA H100 without any data plumbing. Honest timebox: one
attempt; if the env fights us, the error is the deliverable.

  set -a; source .env; set +a
  modal run tasks/proteingym_indels/cua_poet.py
"""
import modal

app = modal.App("cua-poet")

FLASH = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.1.1/"
         "flash_attn-2.1.1+cu118torch2.0cxx11abiFALSE-cp39-cp39-linux_x86_64.whl")

image = (
    modal.Image.debian_slim(python_version="3.9")
    .apt_install("git", "wget", "build-essential")
    .pip_install("torch==2.0.1", index_url="https://download.pytorch.org/whl/cu118")
    .pip_install(FLASH)
    .pip_install("numpy<2", "jsonargparse[signatures]==4.23.1", "fair-esm==2.0.0", "einops", "biotite")
    .run_commands("git clone https://github.com/OpenProteinAI/PoET.git /PoET",
                  "pip install -e /PoET || true")
)
vol = modal.Volume.from_name("cua-cache", create_if_missing=True)


@app.function(gpu="H100", image=image, volumes={"/cache": vol}, timeout=1800)
def poet_smoke():
    import os
    import subprocess
    if not os.path.exists("/cache/poet.ckpt"):
        subprocess.run(["wget", "-c", "https://zenodo.org/records/10061322/files/poet.ckpt?download=1",
                        "-O", "/cache/poet.ckpt"], check=True)
        vol.commit()
    msa = "/PoET/data/BLAT_ECOLX_ColabFold_2202.a3m"
    var = "/PoET/data/BLAT_ECOLX_Jacquier_2013_variants.fasta"
    r = subprocess.run(["python", "/PoET/scripts/score.py", "--ckpt_path", "/cache/poet.ckpt",
                        "--msa_a3m_path", msa, "--variants_fasta_path", var,
                        "--output_npy_path", "/tmp/out.npy", "--batch_size", "8", "--debug"],
                       cwd="/PoET", capture_output=True, text=True)
    out = {"returncode": r.returncode, "stderr_tail": r.stderr[-1500:], "stdout_tail": r.stdout[-500:]}
    if os.path.exists("/tmp/out.npy"):
        import numpy as np
        s = np.load("/tmp/out.npy")
        out["scores_shape"] = list(s.shape)
        out["scores_sample"] = [float(x) for x in s[:5]]
    return out


@app.local_entrypoint()
def main():
    print(poet_smoke.remote())
