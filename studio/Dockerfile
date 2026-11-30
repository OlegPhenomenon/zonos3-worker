# studio-prep worker (docs/architecture/studio-dub-realtime.md): Vast PyWorker + Bandit v2 dialogue separation and emotion2vec+
# large on ONNX Runtime (no PyTorch) + the lab's draft mix (lab/, copied from mobile-universal-dubber tool/studio_dub_lab by CI).
# Every new Vast host pulls the whole image before its first request, so each stage below
# ships only what the worker runs:
#   * CUDA/cuDNN: only the libraries ONNX Runtime's CUDA provider loads for this model (cudart, cuBLAS, cuBLASLt, cuFFT, cuRAND,
#     cuDNN core/ops/adv/graph/heuristic), with GPU code for sm_80/86/89 only (workers are Ampere: the Vast search is
#     compute_cap 860..869, scripts/studio_setup.sh); the provider library itself is pruned the same way
#   * Python: site-packages built in a throwaway stage, no pip in the image
# Layers go from rarely to often changed, so a host that pulled an older tag re-downloads only the top layers.
ARG UBUNTU=ubuntu:22.04

# ---------------------------------------------------------------- CUDA libs (build only)
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04 AS cuda
FROM ${UBUNTU} AS cudalibs
RUN apt-get update && apt-get install -y --no-install-recommends python3 binutils && rm -rf /var/lib/apt/lists/*
# Named sonames are symlinks; COPY of a named symlink copies the target file under the soname. The cuDNN engine libraries (and
# NVRTC for the runtime-compiled ones) serve the cuDNN frontend convolutions of emotion2vec's feature encoder: without them ONNX
# Runtime fails that Conv on CUDA and falls back to the CPU.
COPY --from=cuda /usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.12 /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12 \
     /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.12 /usr/local/cuda/targets/x86_64-linux/lib/libcufft.so.11 \
     /usr/local/cuda/targets/x86_64-linux/lib/libcurand.so.10 /usr/lib/x86_64-linux-gnu/libcudnn.so.9 \
     /usr/lib/x86_64-linux-gnu/libcudnn_adv.so.9 /usr/lib/x86_64-linux-gnu/libcudnn_graph.so.9 /usr/lib/x86_64-linux-gnu/libcudnn_ops.so.9 \
     /usr/lib/x86_64-linux-gnu/libcudnn_heuristic.so.9 /usr/lib/x86_64-linux-gnu/libcudnn_engines_precompiled.so.9 \
     /usr/lib/x86_64-linux-gnu/libcudnn_engines_runtime_compiled.so.9 /usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12 \
     /usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so.12.8 /out/
COPY prune_fatbin.py /src/
RUN python3 /src/prune_fatbin.py /out/libcublas.so.12 /out/libcublasLt.so.12 /out/libcufft.so.11 /out/libcurand.so.10 \
      /out/libcudnn_adv.so.9 /out/libcudnn_graph.so.9 /out/libcudnn_ops.so.9 /out/libcudnn_heuristic.so.9 \
      /out/libcudnn_engines_precompiled.so.9
ARG STUDIO_CUDA_FIT=0
# WPE's complex linear solves (including singular bins) use cuSOLVER.
RUN --mount=type=bind,from=cuda,source=/usr/local/cuda/targets/x86_64-linux/lib,target=/cuda-libs \
    if [ "$STUDIO_CUDA_FIT" = 1 ]; then \
      cp -L /cuda-libs/libcusolver.so.11 /cuda-libs/libcusparse.so.12 /cuda-libs/libnvJitLink.so.12 /out/; \
    fi

# ---------------------------------------------------------------- Python dependencies (build only)
FROM ${UBUNTU} AS pydeps
ARG STUDIO_CUDA_FIT=0
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip binutils && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
COPY prune_fatbin.py /src/
RUN pip3 install --no-cache-dir --target /py -r /tmp/requirements.txt \
 && rm -rf /py/bin /py/onnxruntime/capi/libonnxruntime_providers_tensorrt.so /py/onnxruntime/transformers /py/onnxruntime/tools \
 && find /py -name __pycache__ -prune -exec rm -rf {} + \
 && python3 /src/prune_fatbin.py /py/onnxruntime/capi/libonnxruntime_providers_cuda.so
# Opt-in image. The runtime wheel supplies NVRTC headers; the worker keeps
# using the same CUDA 12.8 libraries already copied from the CUDA stage.
RUN if [ "$STUDIO_CUDA_FIT" = 1 ]; then \
      pip3 install --no-cache-dir --no-deps --only-binary=:all: --target /py \
        cupy-cuda12x==13.6.0 fastrlock==0.8.3 nvidia-cuda-runtime-cu12==12.8.90; \
    fi

# Compile the recurrence from the selected lab ref, not from a second copy.
COPY lab/ /src/lab/
RUN mkdir -p /native && if [ -f /src/lab/dynamics_smooth.c ]; then \
      apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
      && gcc -O3 -std=c11 -fPIC -fno-fast-math -ffp-contract=off -shared \
         /src/lab/dynamics_smooth.c -o /native/_dynamics_smooth.so \
      && rm -rf /var/lib/apt/lists/*; \
    fi

# ---------------------------------------------------------------- image
FROM ${UBUNTU}
ARG STUDIO_CUDA_FIT=0
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/py
ENV STUDIO_DRAFT_CUDA_REQUIRED=${STUDIO_CUDA_FIT}
# The NVIDIA container runtime mounts the driver (libcuda, nvidia-smi) only when asked to.
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
# Binaries run on older 12.x drivers through CUDA minor-version compatibility; don't let the image refuse them.
ENV NVIDIA_DISABLE_REQUIRE=1
# ffmpeg: decodes the source audio, encodes the opus speech stem, cuts the pieces for the mix.
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-distutils ffmpeg libgomp1 ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && ffmpeg -hide_banner -encoders 2>/dev/null | grep -E 'libopus|aac' | wc -l | grep -qx 2
COPY --from=cudalibs /out/ /usr/local/lib/
COPY --from=pydeps /py /py
RUN ldconfig
# Build gate: the CUDA provider's libraries resolve (libcuda.so.1 comes from the host driver at run time) and the worker's imports work.
RUN missing=$(ldd /py/onnxruntime/capi/libonnxruntime_providers_cuda.so | grep 'not found' | grep -v libcuda.so.1); \
    [ -z "$missing" ] || { echo "$missing"; exit 1; }; \
    python3 -c 'import onnxruntime, numpy, scipy, soundfile, nara_wpe, requests, cryptography, vastai.serverless.server.worker'
RUN if [ "$STUDIO_CUDA_FIT" = 1 ]; then \
      python3 -c 'import cupy' && \
      test -z "$(ldd /usr/local/lib/libcusolver.so.11 | grep 'not found' | grep -v libcuda.so.1)"; \
    fi
# Bandit v2 speech branch (CC BY-SA 4.0, see NOTICE-BANDIT.txt) and emotion2vec+ large; CI downloads them from release assets
# into models/.
COPY NOTICE-BANDIT.txt /app/
COPY models/ /app/models/
ENV STUDIO_MODEL=/app/models/bandit_speech.onnx E2V_ONNX=/app/models/emotion2vec STUDIO_CACHE_DIR=/var/studio-cache STUDIO_CACHE_GB=40
# BLAS / OpenMP would otherwise start one thread per host core (20+ on big hosts) in every process.
ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
# The lab code, unchanged (LAB_REF: its commit). Build gate: the mix and the emotion model import.
COPY lab/ /app/lab/
COPY --from=pydeps /native/ /app/lab/
ENV STUDIO_LAB=/app/lab
RUN cd /app/lab && python3 -c 'import mix_clip, dub_mix, channel_match, channel_dynamics, recording_defects, room_layers, perspective, netflix_channel, emotion_ser' \
 && cat LAB_REF
RUN if [ "$STUDIO_CUDA_FIT" = 1 ]; then cd /app/lab \
    && test -s _dynamics_smooth.so && test -s "$STUDIO_MODEL" \
    && python3 -c 'import cuda_wpe, cuda_fit, cuda_master, mix_full, channel_dynamics; assert channel_dynamics._SMOOTH_NATIVE'; fi
COPY __init__.py sep.py vast_worker.py runpod_lb.py draft_source.py draft_render.py /app/studio/
COPY assets/ /app/studio/assets/
# No argument: the Vast PyWorker; `runpod-lb`: the RunPod load-balancing server (runpod_lb.py, the fallback pool).
ENTRYPOINT ["/bin/sh","-c","cd /app && if [ \"$0\" = runpod-lb ]; then exec python3 -u -m studio.runpod_lb; else exec python3 -u -m studio.vast_worker; fi"]
