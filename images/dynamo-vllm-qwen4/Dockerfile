# Qwen4 vLLM build (vllm/vllm-openai:qwen4) + Dynamo 1.7.0 worker (dynamo.vllm), for vllm-omni.
FROM nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0 AS dyn
FROM vllm/vllm-openai:qwen4
COPY --from=dyn /opt/dynamo/wheelhouse/ai_dynamo-1.7.0-py3-none-any.whl /opt/dynamo/wheelhouse/ai_dynamo_runtime-1.7.0-cp311-abi3-manylinux_2_28_x86_64.whl /tmp/wh/
COPY --from=dyn /usr/local/lib/lib*_dynamo.so* /usr/local/lib/libvpx.so* /usr/local/lib/
COPY compat.py /tmp/compat.py
COPY make_overlay.py /opt/omni/make_overlay.py
COPY overlay /opt/omni/overlay
RUN ldconfig \
 && python3 -m pip install --no-cache-dir --break-system-packages --no-deps /tmp/wh/*.whl \
 && python3 -m pip install --no-cache-dir --break-system-packages redis kubernetes zstandard prometheus-client \
 && python3 /tmp/compat.py \
 && rm -rf /tmp/wh /tmp/compat.py
# Deploy with env OMNI_PRELAUNCH_HOOK=/opt/omni/make_overlay.py so a fresh host
# gets the tokenizer overlay model dir (see make_overlay.py).
ENTRYPOINT []
