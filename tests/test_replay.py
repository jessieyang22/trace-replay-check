import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import replay as R  # noqa: E402


def test_pairs_tool_results_by_position_not_id():
    rec = {"info": {"task": {}}, "traj": [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "0", "function": {"name": "a", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "0", "content": "first"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "0", "function": {"name": "b", "arguments": "{\"x\": 1}"}}]},
        {"role": "tool", "tool_call_id": "0", "content": "second"},
        {"role": "assistant", "content": "done"},
    ]}
    steps, _ = R.parse_trace(rec)
    assert steps == [("tool", "a", {}, "first"), ("tool", "b", {"x": 1}, "second"), ("respond", "done")]


def test_same_ignores_python_version_typeerror_prefix():
    assert R.same("Error: invoke() got an unexpected keyword argument 'x'",
                  "Error: Foo.invoke() got an unexpected keyword argument 'x'")
    assert not R.same("a", "b")


def test_trace_time_world_replays_a_real_call():
    tools = R.load_tools("retail", "trace_time")
    world = R.load_world("retail", "trace_time")
    out = R.call(tools, world, "find_user_id_by_name_zip", {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"})
    assert out == "yusuf_rossi_9620"
    # the trace-time world still uses "province", the current one uses "state"
    assert "province" in world["users"]["yusuf_rossi_9620"]["address"]
    cur = R.load_world("retail", "current")
    assert "state" in cur["users"]["yusuf_rossi_9620"]["address"]


def test_gold_slice_keeps_only_named_records():
    world = R.load_world("retail", "trace_time")
    task = {"user_id": "yusuf_rossi_9620", "actions": [
        {"name": "get_order_details", "kwargs": {"order_id": "#W2378156"}}]}
    keep = R.gold_keep(world, "retail", task)
    assert keep["users"] == {"yusuf_rossi_9620"}
    assert keep["orders"] == {"#W2378156"}
    products = {it["product_id"] for it in world["orders"]["#W2378156"]["items"]}
    assert keep["products"] == products
    user = R.user_keep(world, "retail", task)
    assert set(world["users"]["yusuf_rossi_9620"]["orders"]) <= user["orders"]


def test_data_hash_is_order_independent():
    assert R.data_hash({"a": 1, "b": [1, 2]}) == R.data_hash({"b": [1, 2], "a": 1})
