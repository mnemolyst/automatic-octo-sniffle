import json

import modal

FAST_BOOT = True

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_LOG_STATS_INTERVAL": "1",
        }
    )
)

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("mind_meld_vllm_demo")

N_GPU = 1
MINUTES = 60
VLLM_PORT = 8000
ROUTING_REGION = "us-east"

server_args = {
    "image": vllm_image,
    "gpu": f"L4:{N_GPU}",
    "scaledown_window": 5 * MINUTES,
    "max_containers": 1,
    "startup_timeout": 10 * MINUTES,
    "volumes": {
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    "port": VLLM_PORT,
    "routing_region": ROUTING_REGION,
    "target_concurrency": 100,
}

def start_vllm(model_name, served_name):
    import subprocess

    cmd = [
        "vllm",
        "serve",
        model_name,
        "--served-model-name",
        model_name,
        served_name,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--uvicorn-log-level=info",
        "--async-scheduling",
        "--max-model-len",
        "4096",
        "--tensor-parallel-size",
        str(N_GPU),
        "--structured-outputs-config",
        json.dumps({"backend": "xgrammar", "disable_any_whitespace": True}),
    ]

    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]

    return subprocess.Popen(cmd)

@app.server(
    **server_args
)
class QwenServer:
    @modal.enter()
    def start(self):
        self.process = start_vllm("Qwen/Qwen2.5-7B-Instruct", "qwen2.5-7b")

    @modal.exit()
    def stop(self):
        self.process.terminate()

@app.server(
    **server_args
)
class MistralServer:
    @modal.enter()
    def start(self):
        self.process = start_vllm("mistralai/Mistral-7B-Instruct-v0.3", "mistral-7b")

    @modal.exit()
    def stop(self):
        self.process.terminate()
