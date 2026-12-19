# GitHub Publish Instructions

The directory `github_release/` is a self-contained lightweight repository
(code, patches, reports, lightweight result records; no large logits/state
files or binaries).

## Option A: publish this release repository

```bash
cd github_release
git init -b main
git add .
git commit -m "CPU phase-aware attention for mixed prefill/decode: code, patches, reports"
# create an empty repo on GitHub first, then:
git remote add origin git@github.com:<YOUR_USER>/<YOUR_REPO>.git
git push -u origin main
```

## Option B: also keep llama.cpp fork changes in a dedicated fork

The llama.cpp changes are a patch against upstream commit `44d5087`:

```bash
cd /path/to/llama.cpp
git checkout -b cpu-phase-aware-attention 44d5087
git apply /path/to/github_release/patches/llama_cpp_working_tree_full.diff
git add common/arg.cpp common/common.h ggml/include/ggml.h \
        ggml/src/ggml-cpu/ggml-cpu.c ggml/src/ggml-cpu/ops.cpp \
        tools/server/server-context.cpp tools/server/server-queue.cpp \
        tools/server/server-slot-sched.cpp tools/server/server-task.h
git commit -m "cpu: phase-aware mixed prefill/decode attention and PMU/server instrumentation"
# create a fork on GitHub and push:
git remote add fork git@github.com:<YOUR_USER>/llama.cpp.git
git push -u fork cpu-phase-aware-attention
```

Optional: split into two commits matching `patches/0001_*` and
`patches/0002_*` if you want kernel/profiling and server/scheduler changes
reviewed separately.

## Optional: tag a stage release

```bash
cd github_release
git tag -a v0.1-stage -m "Stage report: CPU phase-aware attention experiments"
git push origin main --tags
```
