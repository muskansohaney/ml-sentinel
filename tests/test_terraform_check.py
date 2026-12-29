"""Keep the Terraform emulator check consistent with CI and the docs."""

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "infra" / "terraform" / "scripts" / "check-with-moto.sh"


def ci_terraform_job():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    return workflow["jobs"]["terraform"]


def test_ci_and_docs_use_the_same_moto_image():
    ci_image = ci_terraform_job()["services"]["moto"]["image"]
    assert re.fullmatch(r"motoserver/moto:\d+\.\d+\.\d+", ci_image)

    for path in (SCRIPT, ROOT / "README.md"):
        mentioned = set(re.findall(r"motoserver/moto:[\w.]+", path.read_text()))
        assert mentioned == {ci_image}, f"{path.name}: {mentioned}"


def test_ci_runs_the_check_on_every_environment_without_aws():
    job = ci_terraform_job()
    steps = {step.get("name"): step for step in job["steps"]}
    check = steps["Apply, check, and destroy on Moto"]
    assert check["run"] == "infra/terraform/scripts/check-with-moto.sh"
    assert check["env"]["MOTO_ENDPOINT"].startswith("http://127.0.0.1:")
    # No AWS secrets or OIDC role: the job must never reach real AWS.
    assert "secrets." not in yaml.safe_dump(job)
    assert "id-token" not in str(job.get("permissions", {}))

    environments = sorted(
        path.name for path in (ROOT / "infra" / "terraform" / "environments").iterdir()
    )
    assert environments == ["dev", "prod", "staging"]
    assert 'environments=("${@:-dev staging prod}")' in SCRIPT.read_text()


def test_check_script_uses_only_fake_credentials():
    script = SCRIPT.read_text()
    assert os.access(SCRIPT, os.X_OK)
    assert "export AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test" in script
    assert "unset AWS_PROFILE AWS_SESSION_TOKEN" in script
    # Every AWS CLI call goes through aws_moto, which sets the emulator endpoint.
    assert 'aws_moto() { aws --endpoint-url "$endpoint" "$@"; }' in script
    assert re.findall(r"\baws (s3api|s3|iam|sts)\b", script) == []
    assert re.findall(r"\baws_moto (s3api|iam)\b", script)
