"""Produce linked receipts through the real CPU-injectable diff and pick APIs."""
import json
import os
import struct
import time

from cuda_xray.diff_tester import run_diff_test
from cuda_xray.pick import run_pick


def linked_receipts(binary, entry, pick_path, diff_path, *, faster=False, perturb=False, mode="kl_tol"):
    base = binary.with_name("baseline.bin")
    base.write_bytes(b"reference")
    device = {"name": "NVIDIA GeForce RTX 5090", "sm_arch": "sm_120a", "l2_cache_mib": 96.0,
              "device_index": 0, "device_uuid": "GPU-11111111-1111-1111-1111-111111111111"}
    spec = {
        "id": "graduation", "output_elements": "N", "base_shape": {"N": 128},
        "inputs": [{"name": "x", "elements": "N", "dtype": "f32"}],
        "device": device, "parity_mode": mode,
        "toolchain": {"cuda_version": "13.0", "sm_arch": device["sm_arch"], "cxx_id": "GNU",
                      "cxx_version": "14.2.0", "flags": ["-O3"]},
        "variants": [{"label": name, "binary": str(path), "function_name": entry}
                     for name, path in (("base", base), ("cand", binary))],
    }

    if faster:
        fast = binary.with_name("fast.bin")
        fast.write_bytes(b"fastest")
        spec["variants"].append({"label": "fast", "binary": str(fast), "function_name": entry})
    if perturb:
        spec["tolerance"] = {"atol": 1e-4, "rtol": 1e-5}

    def identity(variant, shape, inputs, guarded, canary, size):
        values = bytearray(inputs["x"])
        if perturb and variant["label"] == "cand":
            struct.pack_into("<f", values, 0, struct.unpack_from("<f", values)[0] + 1e-6)
        return True, guarded[:canary] + bytes(values) + guarded[canary + size:], dict(inputs), ""

    def measure(variant, slot, is_warmup, flush_mib):
        us = {"base": 100.0, "cand": 94.0, "fast": 80.0}[variant["label"]]
        start = time.time()
        time.sleep(0.001)
        end = time.time()
        mid = (start + end) / 2
        return {
            "ok": True, "mode": "bench", "variant": variant["label"], "sm_arch": device["sm_arch"],
            "device": device["name"], "device_index": 0, "device_uuid": device["device_uuid"],
            "dtype": "f32", "N": 128, "output_elements": 128, "slot": slot,
            "run_nonce": os.environ.get("CUDA_XRAY_RUN_NONCE", ""), "warmup": 1, "iters": 3,
            "median_us": us, "raw_samples_us": [us] * 3,
            "measurement_start_s": start, "measurement_end_s": end, "timestamp": end,
            "l2_cache_bytes": 96 * 1024**2, "l2_flushed_bytes": flush_mib * 1024**2,
            "telemetry_device_uuid": device["device_uuid"], "telemetry_sample_intervals_s": [[start, mid]],
            "telemetry_timestamps_s": [mid], "clock_sm_mhz": 2500.0, "power_w": 300.0, "temp_c": 60.0,
        }

    receipt = run_diff_test(spec, exec_fn=identity)
    assert receipt["ok"], receipt.get("error")
    pick = run_pick(spec, diff_receipt=receipt, rounds=3, warmup=1, l2_flush_mib=192,
                    write_cache=False, bench_fn=measure)
    assert pick["ok"], str(pick)[:600]
    pick_path.write_text(json.dumps(pick))
    diff_path.write_text(json.dumps(receipt))
