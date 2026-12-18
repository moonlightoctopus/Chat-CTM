# Error Handling

- Long jobs must survive interruption: autosave regularly and resume from the autosave (runner behaviour).
- Every Kaggle script carries a `timeout`; trainers have a wall-clock budget and early stop, because Kaggle runs cannot be cancelled.
- Treat the laptop/ssh as unreliable: a missing host is reported, not retried in a loop; do not wait on it.
- On a failed run: read the log, find the cause, fix it; do not silently re-queue.
- Report limits plainly (thermal throttling, quota, offline windows) instead of working around them.
- A permission or tool block is reported to the operator, not bypassed.
- Guard against silent degradation: roll back trial-and-error changes when a guard set worsens (v2 guard pattern).
