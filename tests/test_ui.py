"""Tests for the offline local editorial Web UI server and API endpoints."""
import json
import threading
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

from seance_fast.ui import create_server


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(url: str, payload: dict | None = None) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
    with _NO_PROXY_OPENER.open(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_ui_health_inspect_and_batch_job(tmp_path: Path) -> None:
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. Static HTML page serves cleanly without external CDN dependencies
        with _NO_PROXY_OPENER.open(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "SEANCE 2.0" in html and "CORPUS RUN" in html
            assert "https://" not in html and "http://" not in html

        # 2. Health endpoint
        health = _http_json(f"{base}/api/health")
        assert health["status"] == "ok"
        assert health["lexicons_ready"] is True
        assert health["max_workers"] == 6

        # 3. Live inspect detects SenticNet + cross-sentence negation differences
        inspected = _http_json(
            f"{base}/api/inspect",
            {
                "text": "The meal was not bad. Wonderful kindness made a lot of difference today.",
                "families": ["sentic", "huliu", "vader"],
                "include_neg3": True,
                "with_coverage": True,
                "addons": ["afinn"],
            },
        )
        assert inspected["empty_input"] is False
        assert inspected["nwords"] == 13
        assert len(inspected["summary_cards"]) <= 6
        assert inspected["n_changed"] > 0
        assert inspected["top_diff"] is not None
        # Normalized score diffs should be ranked cleanly ahead of integer coverage counts
        assert all(not d.get("is_coverage", False) for d in inspected["diffs"])
        toks = {t["token"]: t for t in inspected["token_annotations"]}
        assert toks["wonderful"]["negated_legacy"] is True
        assert toks["wonderful"]["negated_corrected"] is False
        assert toks["bad"]["negated_legacy"] is True
        assert toks["bad"]["negated_corrected"] is True
        diff_names = {d["feature"] for d in inspected["diffs"]}
        assert "polarity" in diff_names
        assert any("hu_liu_" in name for name in diff_names)

        empty_res = _http_json(
            f"{base}/api/inspect",
            {"text": "   ", "families": ["vader"], "include_neg3": False},
        )
        assert empty_res["empty_input"] is True
        assert empty_res["n_changed"] == 0
        assert empty_res["token_annotations"] == []

        # 4. Batch job creates Parquet + manifest + diff report
        in_dir = tmp_path / "docs"
        in_dir.mkdir()
        for i in range(6):
            (in_dir / f"d{i}.txt").write_text(
                f"This not terrible. Good friend number {i} helped a lot today.",
                encoding="utf-8",
            )
        out_pq = tmp_path / "out_ui.parquet"
        started = _http_json(
            f"{base}/api/jobs",
            {
                "input_path": str(in_dir),
                "outfile": str(out_pq),
                "mode": "corrected",
                "workers": 2,
                "use_float32": True,
                "families": ["sentic", "vader", "huliu"],
                "write_manifest": True,
                "write_diff_report": True,
            },
        )
        job_id = started["job_id"]

        final = None
        for _ in range(50):
            job = _http_json(f"{base}/api/jobs/{job_id}")
            if job["status"] != "running":
                final = job
                break
            time.sleep(0.1)

        assert final is not None
        assert final["status"] == "done"
        assert final["n_docs"] == 6
        assert out_pq.is_file()
        assert Path(final["manifest_path"]).is_file()
        assert "SEANCE Legacy vs Corrected Diff Report" in final["diff_report_preview"]
        tbl = pq.read_table(out_pq)
        assert tbl.num_rows == 6
    finally:
        server.shutdown()
        server.server_close()
