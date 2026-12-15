

def test_the_player_and_a_weights_change_come_back_with_the_episode():
    import json as _json

    from thesis.datasets.agent_transcripts import build_episode

    player = {"backend": "llama", "model": "qwen4", "weights": "w-0123456789abcdef"}
    rows = [{"role": "system", "content": "prompt"},
            {"role": "user", "content": _json.dumps({"text": "go", "images": [], "player": player})}]
    built = build_episode([(0, rows)], 1)
    assert built["player"] == player and built["weights_changed"] is False
    rows.append({"role": "player", "content": _json.dumps({"weights_changed": {"from": {}, "to": {}}})})
    built = build_episode([(0, rows)], 1)
    assert built["weights_changed"] is True and [m["role"] for m in built["messages"]] == ["system", "user"]
