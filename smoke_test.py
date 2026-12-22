#!/opt/venv/bin/python
"""Check that this image works.

smoke-test            everything, downloads GPT-2 small (~0.5 GB)
smoke-test --quick    skip the model download
smoke-test --no-gpu   imports and CPU checks only (for a machine without an NVIDIA GPU)
Exit code is non-zero if anything failed.
"""
import subprocess
import sys

QUICK, NO_GPU = "--quick" in sys.argv, "--no-gpu" in sys.argv
failed = []


def check(name, code, timeout=300):
    """Run a snippet in its own process, so a crash can't take down the test."""
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
        ok, text = p.returncode == 0, p.stdout if p.returncode == 0 else p.stderr
        detail = (text.strip().splitlines() or [""])[-1][:300]
    except subprocess.TimeoutExpired:
        ok, detail = False, f"timed out after {timeout}s"
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failed.append(name)


check("python 3.13", "import sys; assert sys.version_info[:2] == (3, 13), sys.version; print(sys.version.split()[0])")

for mod in [
    "torch", "torchvision", "transformer_lens", "sae_lens", "sae_vis", "circuitsvis", "circuit_tracer", "eindex",
    "einops", "jaxtyping", "nnsight", "transformers", "datasets", "peft", "accelerate", "bitsandbytes",
    "optimum.quanto", "liveplot", "plotly", "anywidget", "cv2", "sklearn", "hdbscan", "umap", "gymnasium", "ale_py",
    "envpool", "mujoco", "mujoco_warp", "inspect_ai", "openai", "anthropic", "wandb", "ipykernel",
]:
    check(f"import {mod}", f"import {mod}; print(getattr({mod.split('.')[0]}, '__version__', 'ok'))")

check("TransformerLens 4, tiny model on CPU", """
import torch
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
cfg = TransformerBridgeConfig(n_layers=1, d_model=16, n_ctx=8, d_head=8, n_heads=2, d_mlp=32, d_vocab=50,
                              act_fn='relu', architecture='TransformerLensNative')
m = TransformerBridge.boot_native(cfg)
logits, cache = m.run_with_cache(torch.zeros(1, 4, dtype=torch.long))
assert logits.shape == (1, 4, 50)
print(tuple(logits.shape), len(cache), 'activations')
""")
check("mujoco headless render", """
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size="1"/></worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 64, 64); r.update_scene(d); print(r.render().shape)
""")

if not NO_GPU:
    check("GPU works", """
import torch
assert torch.cuda.is_available(), 'no GPU visible, or host driver older than 580 (see nvidia-smi)'
a = torch.randn(512, 512)
assert torch.allclose((a.cuda() @ a.cuda()).cpu(), a @ a, atol=1e-2)
print(torch.cuda.get_device_name(), 'CUDA', torch.version.cuda)
""")
    if not QUICK:
        check("GPT-2 small on GPU", """
import torch
from transformer_lens.model_bridge import TransformerBridge
m = TransformerBridge.boot_transformers('gpt2', device='cuda')
m.enable_compatibility_mode()
toks = m.to_tokens('The Eiffel Tower is in the city of').to('cuda')
logits, cache = m.run_with_cache(toks)
print('next token', repr(m.to_string(logits[0, -1].argmax().unsqueeze(0))), len(cache), 'activations')
""", timeout=900)

print(f"\n{len(failed)} failed" + (": " + ", ".join(failed) if failed else " - all good"))
sys.exit(1 if failed else 0)
