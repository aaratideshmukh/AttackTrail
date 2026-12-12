import json

from attacktrail.cli import main
from attacktrail.dashboard import _metrics, build_html

REPORT = """ranked 2,000,041 nodes active after the training period, 56 of them attack nodes \
(random-ranking AP would be 0.000028)
ROC AUC            0.9766
Average precision  0.0844
recall@10         5.4%
recall@1,000      50.0%

per attack (rank of its first node in the alert list):
                                  attack  nodes  best_rank  median_rank
nginx backdoor #1 (Drakon), host crashed     11       50.0       2962.5
"""


def test_metrics_are_parsed_from_the_report():
    m = _metrics(REPORT)
    assert m["auc"] == 0.9766 and m["ap"] == 0.0844 and m["n_nodes"] == 2_000_041
    assert m["recall"] == {"10": 5.4, "1000": 50.0}
    assert m["per_attack"] == [{"attack": "nginx backdoor #1 (Drakon), host crashed",
                                "nodes": 11, "best": 50.0, "median": 2962.5}]


def test_dashboard_is_self_contained_and_never_injects_log_text(tmp_path):
    evil = "</script><img src=x onerror=alert(1)>"  # file names in logs are attacker-controlled
    (tmp_path / "report.txt").write_text(REPORT)
    (tmp_path / "history.json").write_text(json.dumps({"history": [
        {"epoch": 1, "train_loss": 1.0, "val_loss": 0.7, "seconds": 3}]}))
    (tmp_path / "top_alerts.csv").write_text(f"idx,score,kind,label,is_attack\n1,9.5,file,{evil},True\n")
    (tmp_path / "stories.json").write_text(json.dumps([{
        "rank": 1, "score": 9.5, "start": "04-06 15:00:00", "end": "04-06 15:10:00",
        "nodes": [{"id": 1, "label": evil, "kind": "file", "seed": True, "member": True,
                   "attack": "x"}],
        "links": [], "timeline": [], "more": 0}]))
    (tmp_path / "stories_judged.csv").write_text("rank,nodes,attack_nodes,purity,attacks\n1,2,1,0.5,x\n")

    assert main(["dashboard", str(tmp_path)]) == 0
    html = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert html == build_html(tmp_path)
    assert evil not in html  # "</" is escaped inside the embedded JSON
    assert html.count("</script>") == 2  # only the page's own two script blocks
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "")  # nothing fetched
    assert "Content-Security-Policy" in html
