import json

from legalsum import env_report


def test_collect_has_reproducibility_fields() -> None:
    report = env_report.collect()
    for key in ("python", "os", "logical_cpus", "ram_gb", "accelerator", "git_commit", "packages"):
        assert key in report
    assert report["packages"]["legalsum"] is not None
    assert isinstance(report["accelerator"]["cuda_available"], bool)


def test_main_json_is_valid(capsys) -> None:
    assert env_report.main(["--json"]) == 0
    assert "python" in json.loads(capsys.readouterr().out)
