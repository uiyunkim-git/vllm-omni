"""central refuses a deploy whose embedding mode differs from the live one."""
import pytest

pytestmark = pytest.mark.unit

E = "Qwen/Qwen3-Embedding-0.6B"


def dep(id, model=E, emb=True, status="running"):
    return {"id": id, "model": model, "served_model_name": model, "is_embedding": emb, "status": status}


def test_chat_replica_of_a_live_embedding_model_is_refused(central_main):
    msg = central_main.embedding_mode_conflict({"model": E, "served_model_name": E}, [dep("9bb7e895")])
    assert msg and "9bb7e895" in msg and "is_embedding=true" in msg


def test_matching_mode_is_fine(central_main):
    assert central_main.embedding_mode_conflict(
        {"model": E, "served_model_name": E, "is_embedding": True}, [dep("9bb7e895")]) is None


def test_stopped_deployments_and_other_names_do_not_count(central_main):
    deps = [dep("old", status="stopped"), dep("x", model="openai/gpt-oss-120b", emb=False)]
    assert central_main.embedding_mode_conflict({"model": E, "served_model_name": E}, deps) is None


def test_embedding_replica_of_a_chat_model_is_refused(central_main):
    msg = central_main.embedding_mode_conflict(
        {"model": "openai/gpt-oss-120b", "is_embedding": True}, [dep("6a", model="openai/gpt-oss-120b", emb=False)])
    assert msg and "is_embedding=false" in msg
