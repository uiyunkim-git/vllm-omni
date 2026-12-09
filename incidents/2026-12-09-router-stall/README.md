# 2026-12-09 gpt-oss requests stuck at the frontend (andani)

Symptom: frontend `dynamo_frontend_queued_requests` / awaiting_first_token ~13k
while every andani replica ran only ~890 requests with waiting=0, and the router
occupancy per worker (~4.2k, in "Selected worker ... occupancy=" log lines) far
exceeded the worker's `dynamo_component_inflight_requests`. Served requests had
0.7s TTFT; the rest never started and were cancelled en masse when clients gave
up (12:16Z: ~30k cancellations). 11:46-11:52Z andani ran 0 requests at all.

Cause: andani's Docker default nofile limit. Each in-flight request holds a TCP
response stream from the worker back to the frontend (:11436); past the limit
the worker logs `Failed to create response stream: Too many open files (os
error 24)` and the frontend waits for a prologue that never comes (Dynamo's
DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS is unset by default = wait forever).
neuron's Docker default was high, so this appeared only after gpt-oss moved.

Fix: worker template sets ulimits nofile 1048576; frontends set
DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS=60 (stuck requests migrate).

Files: frontend-metrics-121159.txt (frontend /metrics during the stall),
frontend-log-1130-1158.txt.gz (frontend log minus per-request received/completed
lines), frontend-proc.txt.

Diagnose next time:
- compare the frontend's active/queued counts with the sum of workers' `dynamo_component_inflight_requests`
- grep the worker logs for "os error 24"
