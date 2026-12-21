"""R12 DINOv2-L extractor for one product. Run in the assembled work directory."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
large = Path.cwd() / "external12/large"
sys.path.insert(0, str(large))
from extract import (AutoImageProcessor, AutoModel, torch, torchvision, transformers,
                     np, files, sha, loadimage, rotate, log)


def ensure(condition, message):
    if not condition:
        raise RuntimeError(message)


def stats(x):
    return {"shape": list(x.shape), "dtype": str(x.dtype), "mean": float(x.mean(dtype="d")),
            "std": float(x.std(dtype="d")), "sha256": hashlib.sha256(np.ascontiguousarray(x)).hexdigest()}


def input_files(product):
    base = Path.cwd() / "transfer27/data" / product
    spec = json.loads((base / "manifest.json").read_text())
    ensure(set(spec) == {"category", "support", "test"} and spec["category"] == product
           and all(set(item) == {"file"} for item in spec["test"]), "Use the staged label-free manifest.")
    refs = [base / name for name in spec["support"]]
    queries = [base / item["file"] for item in spec["test"]]
    ensure(len(refs) == 5 and len(queries) == 64 and len(set(refs + queries)) == 69,
           "Expected 5 references and 64 distinct queries.")
    return refs, queries


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not args.cpu:
        ensure(torch.cuda.is_available(), "CUDA unavailable. Check PyTorch, CUDA_VISIBLE_DEVICES and the GPU driver.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device("cpu" if args.cpu else "cuda:0")
    product = args.product
    ensure(product.replace("_", "").replace("-", "").isalnum(), "Invalid product name.")
    refs, queries = input_files(product)
    path = large / "raw"
    for name, digest in files.items():
        ensure(sha(path / name) == digest, f"Model checksum mismatch for {name}")
    angles = json.loads((large / "angles.json").read_text())
    ensure(len(angles) == 30, "Expected the 30 original rotation angles.")
    hardware = dict(device=str(device), name="CPU" if args.cpu else torch.cuda.get_device_name(0),
                    cuda=torch.version.cuda, precision="float32", tf32=False, batch=2,
                    extractor=sha(Path(__file__)))
    log(product, "load", hardware)
    proc = AutoImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    model = AutoModel.from_pretrained(path, local_files_only=True, attn_implementation="sdpa")
    model = model.eval().to(device=device, dtype=torch.float32)
    ensure(len(model.encoder.layer) == 24 and model.config.num_register_tokens == 4, "Wrong encoder.")
    conv = model.embeddings.patch_embeddings.projection
    ensure(conv.kernel_size == conv.stride == (14, 14) and conv.padding == (0, 0), "Wrong patch embedding.")

    def tok(images, projection=None):
        z = proc(images=images, return_tensors="pt", do_resize=True, size={"height": 448, "width": 448},
                 do_center_crop=False, crop_size={"height": 448, "width": 448}).to(device)
        ensure(z["pixel_values"].dtype == torch.float32, "Expected FP32 input.")
        if projection is not None:
            ring = conv(z["pixel_values"]).flatten(2).transpose(1, 2).contiguous().cpu().numpy()
            ensure(ring.shape == (len(images), 1024, 1024) and ring.dtype == np.float32
                   and np.isfinite(ring).all(), "Invalid patch projection.")
            projection[:] = ring
        hidden = model(**z, output_hidden_states=True, output_attentions=False).hidden_states
        x = torch.stack([hidden[i][:, 5:1029, :] for i in range(13, 6, -1)]).mean(0)
        x = x.cpu().numpy().reshape(len(images), 32, 32, 1024)
        ensure(x.dtype == np.float32 and np.isfinite(x).all(), "Invalid patch features.")
        return x

    checks = [loadimage(refs[0]), loadimage(queries[0])]
    original = [tok([im]) for im in checks]
    model.encoder.layer = model.encoder.layer[:13]
    diff = [float(np.max(np.abs(a - tok([im])))) for a, im in zip(original, checks)]
    ensure(max(diff) < 1.e-5, f"Full-model vs 13-layer prefix difference {diff}")
    log(product, "prefix max errors", diff)
    if args.smoke:
        projection = np.empty((2, 1024, 1024), dtype="f")
        batch = tok(checks, projection)
        print(json.dumps(dict(product=product, hardware=hardware, prefix_difference=diff,
                              features=stats(batch), projection=stats(projection),
                              batch_vs_singleton_max=float(np.max(np.abs(batch - np.concatenate(original)))))),
              flush=True)
        log("PASS", product, "two-image encoder smoke")
        return
    del checks, original
    cache = Path.cwd() / "transfer27/runs" / product / "large/cache"
    cache.mkdir(parents=True, exist_ok=True)
    sig = dict(protocol="Lreg13_7-13_slow448_v1", weights=files["model.safetensors"], angles=sha(large / "angles.json"),
               torch=torch.__version__, torchvision=torchvision.__version__, transformers=transformers.__version__,
               references=[sha(p) for p in refs], queries=[sha(p) for p in queries])
    ensure(len(set(sig["references"] + sig["queries"])) == 69, "Repeated image digest.")
    info = cache / "software.json"
    state = dict(inputs=sig, prefix_difference=diff, threads=1, hardware=hardware)
    if info.exists():
        ensure(json.loads(info.read_text()) == state, "Cache input or hardware changed. Use a clean work directory.")
    else:
        ensure(not list(cache.glob("*.npy")), "Unexpected feature cache with no software.json.")
        tmp = cache / "software.json.part"
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(info)

    def allocate(name, shape):
        return np.lib.format.open_memmap(cache / (name + ".build"), mode="w+", dtype="f", shape=shape)

    def publish(name):
        dest = cache / (name + ".npy")
        (cache / (name + ".build")).replace(dest)
        log(product, "ready", dest.name)

    # Preserve the old group order and pair boundaries. The last reference view is a singleton.
    for i in (0, -1, 1, 2, 3, 4):
        name = "test" if i < 0 else str(i)
        if (cache / (name + ".npy")).is_file() and (i >= 0 or (cache / "proj.npy").is_file()):
            log(product, "resume", name)
            continue
        n = len(queries) if i < 0 else 31
        values = allocate(name, (n, 32, 32, 1024))
        if i < 0:
            proj = allocate("proj", (n, 1024, 1024))
        else:
            reference = loadimage(refs[i])
        for j in range(0, n, 2):
            if i < 0:
                images = [loadimage(p) for p in queries[j:j+2]]
                values[j:j+2] = tok(images, proj[j:j+2])
            else:
                images = [rotate(reference, angles[k-1]) if k else reference for k in range(j, min(n, j+2))]
                values[j:j+2] = tok(images)
            if j % 16 == 0:
                log(product, name, min(n, j+2), "/", n)
        values.flush()
        del values
        if i < 0:
            proj.flush()
            del proj
            publish("proj")
        publish(name)
    log(product, "feature extraction complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product")
    parser.add_argument("--cpu", action="store_true", help="Opt into CPU execution for diagnostics.")
    parser.add_argument("--smoke", action="store_true", help="Test the first support and query without writing caches.")
    run(parser.parse_args())
