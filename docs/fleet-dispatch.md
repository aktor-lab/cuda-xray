# Independent fleet picks

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai)

Use one baseline and candidate set per GPU. Different nodes can work at the same time, including across sites, because each job runs an independent ABBA experiment. Each result applies to its own host ISA, chip, architecture and UUID. Collective benchmarks still require an eligible local cluster.

## Run a batch

1. Place the same version of cuda-xray on every host. Pin the executable with `cuda_xray_bin` for isolated installations. Use `"host": "localhost", "transport": "local"` on the controller for local execution. SSH remains the default. Local nodes cannot carry SSH settings.
2. Configure one GPU per node with `device_uuid`, `chip`, `arch`, `host_isa` and a site-approved `reservation_check_cmd` argument array. The hook must report permission for this job, fail on expiry or reclaim, and return within two seconds. Obtain external leases and run any required site wrappers separately. Dispatch cannot grant a reservation. GUI allowances still require explicit configuration.
3. Run a fresh diff-test on each target. Prepare a jobs file keyed by the node names in the fleet. Use absolute paths on the respective nodes. Replace each placeholder with a SHA-256 digest. The spec hash covers the exact file bytes. The diff hash is the verified `receipt_sha256` inside the version 3 receipt.

```json
{
  "workstation": {
    "spec": "/work/run1/spec.json",
    "spec_sha256": "<64 lowercase hex characters>",
    "diff_receipt": "/work/run1/diff.json",
    "diff_receipt_sha256": "<64 lowercase hex characters>",
    "out_dir": "/work/run1/results"
  },
  "arm": {
    "spec": "/work/run2/spec.json",
    "spec_sha256": "<64 lowercase hex characters>",
    "diff_receipt": "/work/run2/diff.json",
    "diff_receipt_sha256": "<64 lowercase hex characters>",
    "out_dir": "/work/run2/results"
  }
}
```

```sh
cuda-xray fleet discover --fleet fleet.json
cuda-xray fleet validate --fleet fleet.json
cuda-xray fleet topo --fleet fleet.json
cuda-xray fleet status --fleet fleet.json
cuda-xray fleet dispatch --fleet fleet.json --jobs jobs.json --out-dir reports/batch1
```

Discovery with a fleet file probes the configured endpoints. UUID-scoped topology skips peer and host-wide PCI probes. For collective planning, use the full topology of an approved multi-device host.

## Interpret the evidence

Use fresh output directories. Each node stores its own diff.json and full pick.json. The controller stores fleet_dispatch.json and per-node summaries with the pick file hash. Read the enclosing job status and cleanup proof before using a result. An interrupted or quarantined job may leave partial output. NO_WINNER means the picker found insufficient evidence to promote a candidate. No cache entries are written.

The controller reports elapsed wall time and the sum of per-job durations including setup, validation and cleanup. These values describe scheduling overlap. Use the per-node raw timing samples for performance analysis. No cross-SKU speedup or fleet-wide winner is calculated.

Treat QUARANTINED as a stop for that node. Confirm the original process group is gone and reconcile the owned lock and reservation before another run. Other independent jobs may still finish.
