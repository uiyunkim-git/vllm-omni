"""Patch Dynamo 1.7.0 imports that the newer qwen4 vLLM build no longer has.
Only the optional forward-pass-metrics scheduler uses these names (off by default)."""
import re, sys, pathlib
D = pathlib.Path("/usr/local/lib/python3.14/dist-packages/dynamo/vllm")
p = D / "instrumented_scheduler.py"
s = p.read_text()
old = "from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec\n"
new = ("try:\n    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec\n"
       "except ImportError:  # qwen4 vLLM build: KV specs reworked; FPM scheduler unsupported\n"
       "    from vllm.v1.kv_cache_interface import MambaSpec\n"
       "    class FullAttentionSpec: pass\n    class SlidingWindowSpec: pass\n")
assert old in s, "pattern not found"
p.write_text(s.replace(old, new))
print("patched", p)

# 2) SpeculativeConfig in the qwen4 vLLM build has no `disable_lookahead_block_hashes`
#    (lookahead hashing is gone there), so only add it when the field exists.
p = D / "args.py"
s = p.read_text()
old = '''    engine_config.speculative_config = {
        "disable_lookahead_block_hashes": True,
        **(spec or {}),
    }'''
new = '''    from vllm.config import SpeculativeConfig as _SC
    extra = ({"disable_lookahead_block_hashes": True}
             if "disable_lookahead_block_hashes" in getattr(_SC, "__dataclass_fields__", {}) else {})
    engine_config.speculative_config = {**extra, **(spec or {})}'''
assert old in s, "args pattern not found"
p.write_text(s.replace(old, new))
print("patched", p)
