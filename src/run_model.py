import modal

vol = modal.Volume.from_name("LLM-classification")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "accelerate", "pandas", "tqdm", "datasets", "matplotlib", "numpy", "scikit-learn", "lightgbm", "xgboost")
    .env({"HF_HOME": "/data/hf_cache"})
    .add_local_file("Credit_classification.py", "/root/Credit_classification.py")
)

app = modal.App("LLM-classification-UCI-skin", image=image)

@app.function(
    gpu="H100",
    volumes={"/data": vol},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=8 * 3600,
)
def run():
    import os, runpy
    try:
        runpy.run_path("/root/Credit_classification.py", run_name="__main__")
    finally:
        vol.commit()

@app.local_entrypoint()
def main():
    run.remote()