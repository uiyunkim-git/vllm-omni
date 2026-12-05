Qwen/Qwen4-35B-A3B-FP8 snapshot 4d35041fcd017a5608bd83bb65388757919d029c + tokenizer-compat/{tokenizer.json,chat_template.jinja} at top level,
so the Dynamo 1.7.0 Rust frontend (no qwen4 tiktoken support) can tokenize and template. vLLM itself still
uses the reference Qwen4Tokenizer (tokenizer_config.json auto_map + tiktoken.model). Created 2026-12-04.
chat_template.jinja: added alias reasoning_effort 'none' -> 'off' (vLLM recipe spelling).
