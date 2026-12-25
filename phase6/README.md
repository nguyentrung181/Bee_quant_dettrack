# Phase 6: re-quantize and optimize the graph (B1–B4)

The toolchain is QAIRT 2.43, with the host build in WSL Ubuntu-22.04 (`~/venv-qairt-243`). Models run on board `$BEE_BOARD:/AI/bee`, using the kit at `/var/roothome/AI/dung/qnn243_kit`.

## Checking progress

- `phase6/QUEUE_LOG.md`: one line per step (START, OK, FAIL, with time and key numbers).
- `phase6/results/SUMMARY.md`: results table, refreshed after every eval.
- `phase6/logs/`: full log for each step (`build_*`, `lat_*`, `acc_*`, `eval_*`, `qhas_*`).

## Variants

| Name | ONNX | Quant | Purpose |
|---|---|---|---|
| fp32_g0 | original | FP32 (ORT, host) | Reference run through the same decode/eval chain |
| v1_g0_w8a16 | original | W8A16 min-max | B1: change the toolchain only (context binary O2/O3, NHWC I/O) |
| v2_g12_w8a16 | G1+G2 | W8A16 | B2: Focus replaced by Conv6x6 s2, plus Sigmoid on the heads |
| v3_g12_w8a8 | G1+G2 | W8A8 min-max | B3 |
| v6_g0_w8a8 | original | W8A8 | Control: does G2 fix W8A8? |
| v4_g12_w8a8_cle | G1+G2 | W8A8 + CLE | B3 |
| v5_g12_w8a8_pct | G1+G2 | W8A8 percentile 99.99 | B3 |
| v7_g1_w8a16 | G1 | W8A16 | Attribution of G1's latency effect |

- **G1** replaces the Focus layer (6 Slice + Concat + Conv3x3) with one equivalent Conv6x6 stride 2.
- **G2** appends Sigmoid to the 3 raw heads, so outputs fall in [0,1]. The decoder reads `sigmoid_in_graph` from the meta file.
- **F32 gate** passed for both: SQNR ≥ 114 dB, and 454/454 detections are identical (`phase6/results/gate_*.json`).

**Calibration set:** 200 frames, taken from frame ≥1200 of the 5 videos (outside the GT range), seed 42. See `phase6/data/calib_640/manifest.json`.

**Eval setup:** first 600 frames, conf 0.5, NMS 0.5, float boxes (no `--int-boxes`).

## Queue stages (`tools/overnight_queue.sh`)

1. For each variant: build, then latency O3/O2 (1 frame × 200 runs, burst, basic profiling). Keep the context with the faster accelerator time (`build/<name>/best_O`). Then run 600 frames of Video2 on that context, then eval and TrackEval.

Board uploads reset after about 10–40 MB per connection, but downloads work normally. Uploads therefore go in 8 MB chunks with md5 checks, and inputs go 3 files per scp. Each attempt is capped at 60 s.
2. Finalists (v1, v2, best W8A8) run on the remaining 4 videos. FP32 runs through ORT on the host.
3. B4: build an optrace context, run detailed+optrace on the board, then QHAS on the host (`build/<name>/optrace_O3/`).

To restart, run this from PowerShell. Variants that are already built are skipped.

```
$cmd = 'cmd.exe /c start "bee6_queue" /min "C:\Program Files\Git\bin\bash.exe" -lc "cd /d/Bee && bash phase6/tools/overnight_queue.sh >> phase6/logs/queue_stdout.log 2>&1"'
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = 'D:\Bee' }
```
