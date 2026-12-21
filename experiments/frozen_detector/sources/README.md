# Rebuilding the frozen image scorer

The source bundle contains the detector code and small files used by the RGB scoring path. The dependency directories, compiled objects, images, earlier score tables and weights are deliberately separate. Files in `base/` are unchanged. The included source covers this inference job. Some historical modules contain unused entry points for different datasets or evaluation protocols.

## Source integrity

The original run used the full historical lock chain, including two old result files. Neither file contributes to inference. For a new installation `assemble.py` first checks all files against `base.sha256` and verifies the four model files against `model.sha256`. It creates a new directory, omits only `freeze12/tables/final.json` and `freeze12/tables/scores.csv.gz` from the *derived* freeze lock, recomputes the three affected parent lock hashes and records the old and new digests in `assembly.json`. The original locks remain under `base/`. All computational source is checked for byte identity. The derived design-lock digest in a fresh run will differ from the one in the original forecast seals.

## Reconstruct an environment

Use an isolated Linux x86-64 Python 3.12 environment. The recorded build used Python 3.12.16 and GNU g++ 14.2.0. The scripts also use Bash, GNU coreutils, flock, curl, and a writable POSIX filesystem supporting symlinks. The package lists record the installed distribution versions in each search path. The small and large branches use different safetensors versions. Install the pinned packages from your available wheel sources or a local wheelhouse. Availability of these exact builds on public indexes has not been tested. Here is an example from this directory.

```bash
set -e
V="$(pwd)/../vendor"
mkdir -p "$V/external12/large/"{deps,etc,raw} "$V/external12/small/"{deps,model} "$V/libs"
python -m pip install --no-deps -r python.txt
python -m pip install --no-deps --target "$V/libs" -r libs.txt
python -m pip install --no-deps --target "$V/external12/small/deps" -r small.txt
python -m pip install --no-deps --target "$V/external12/large/etc" -r etc.txt
python -m pip install --no-deps --target "$V/external12/large/deps" --extra-index-url https://download.pytorch.org/whl/cpu -r large.txt
```

Obtain the model files from the original providers in compliance with their terms. The pinned DINOv2-L source and three required checksums are also given in `base/external12/large/get.py`. The small model URL uses a moving revision, so the checksum is authoritative. If it no longer matches, obtain the recorded revision from a verified local cache.

```bash
L=https://huggingface.co/facebook/dinov2-with-registers-large/resolve/e4c89a4e05589de9b3e188688a303d0f3c04d0f3
for name in config.json preprocessor_config.json model.safetensors; do
  curl -fL "$L/$name" -o "$V/external12/large/raw/$name"
done
curl -fL https://huggingface.co/facebook/dinov2-with-registers-small/resolve/main/model.safetensors -o "$V/external12/small/model/s.safetensors"
sha256sum_file="$(pwd)/model.sha256"
(cd "$V" && sha256sum -c "$sha256sum_file")
bash smoke.sh "$V"
python -B assemble.py "$V" ../live
```

`smoke.sh` uses a clean temporary tree. It checks the source manifests, compiles both C++ extensions, builds the anonymous staging tree and imports prediction, context and small-encoder modules. It reads model file hashes but performs no RGB inference. The inherited R8 `smoke.log` used the installed dependency directories. The R9 staging check in `r9_smoke.log` was rerun using the R9 launcher. Both regenerated shared-object hashes matched the binaries used for this run. The smoke test does not establish that a new wheel installation will yield identical floating-point outputs.

## Run with a new output location

Place the `full/` source bundle inside a clean copy of the R9 protocol and acquisition tree. Follow the parent README. From `full/`, run `bash scheduler/launch.sh "$(pwd)/live"`. Use a new output directory for each replication. The runner checks `../DATA.sha256` and each verified acquisition manifest before it reads image inputs. Preserve the acquisition filenames and ordering exactly. The RGB stage relies on the original archive's ordered image files, with labels excluded from the scorer's own manifest.
