# Memory V3 — experimental beta runtime

V3 is enabled through the ordinary ZeAlfie beta launch for supported dense streaming configurations in the ACTIVE CPU and GPU planners. No environment variable or per-cell GPU option is required.

The change prices file-backed cache residency from the provider's bounded mappings, including the transient extra mapping and the two owned raw-frame copies. Other workspace, worker, rejection/output and device-memory protections remain in force. Unsupported configurations or model/ceiling errors use conservative historical accounting.

ACTIVE tile ceilings are evaluated using historical contexts with the same scheduler, resource facts and full phase guards. A previously infeasible historical stream plan may use the explicitly bounded V3 path; it still must pass the current host/device guards. No scientific reducer or frozen V1/V2 model is changed.

This is a prototype, not physical-memory or CUDA qualification. Short controlled decision checks cover actual GPU planning, cap pruning, worker trials and historical fallback. Scientific/performance comparison on M106 is pending human validation after the beta update.

Version remains 5.1.8. Main is not changed by this beta delivery.
