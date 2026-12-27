"""Check the training guide without launching a real training task."""

from pathlib import Path

from streamlit.testing.v1 import AppTest


def _html(app):
    assert not app.exception, [e.message for e in app.exception]
    return "\n".join(element.proto.body for element in app.get("html"))


def test_training_guide_tracks_pending_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("BLOODCELL_BACKEND", "mock")
    monkeypatch.setenv("BLOODCELL_MOCK_STORE", str(tmp_path / "mock"))
    path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(path), default_timeout=40).run()
    initial = _html(app)
    controls = [w for w in [*app.selectbox, *app.number_input] if (w.key or "").startswith("new_")]
    assert len(controls) == 7
    assert all(w.proto.help for w in controls)
    assert initial.count('class="parameter-tip"') >= len(controls)
    assert "187 次" in initial and "5,610 次" in initial

    app.number_input(key="new_batch_size").set_value(32)
    app.number_input(key="new_epochs").set_value(2)
    changed = _html(app.run())
    assert "374 次" in changed and "748 次" in changed
    assert "5,610 次" not in changed
    assert "run" not in app.query_params

    restored = _html(app.selectbox(key="new_model_id").select("M3").run())
    assert "五层卷积" in restored and "5,610 次" in restored
    assert app.number_input(key="new_lr").value == 0.0005
    assert app.selectbox(key="new_optimizer").value == "AdamW"
    assert app.selectbox(key="new_activation").value == "GELU"
    assert "run" not in app.query_params
