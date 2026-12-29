#!/usr/bin/env bash
# Apply each Terraform environment to Moto, a local AWS emulator, check what
# it created, plan again, and destroy it. No AWS account, credentials, or
# cost: every request goes to MOTO_ENDPOINT.
#
#   docker run -d --rm --name ml-sentinel-moto -p 127.0.0.1:15000:5000 motoserver/moto:5.2.7
#   MOTO_ENDPOINT=http://127.0.0.1:15000 infra/terraform/scripts/check-with-moto.sh
#
# Runs in a temporary copy of infra/terraform, so no state or provider files
# are written to the repository.
set -euo pipefail

endpoint="${MOTO_ENDPOINT:-http://127.0.0.1:15000}"
environments=("${@:-dev staging prod}")
read -r -a environments <<< "${environments[*]}"
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

# Fake credentials; Moto accepts any. Never fall back to a real profile.
export AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test
export AWS_DEFAULT_REGION=ap-southeast-2 AWS_EC2_METADATA_DISABLED=true
unset AWS_PROFILE AWS_SESSION_TOKEN
export TF_IN_AUTOMATION=1 TF_INPUT=0

if ! curl -sf -o /dev/null "$endpoint/moto-api/"; then
  echo "Moto is not reachable at $endpoint." >&2
  exit 1
fi

aws_moto() { aws --endpoint-url "$endpoint" "$@"; }

cp -r "$source_dir" "$work_dir/terraform"
rm -rf "$work_dir"/terraform/environments/*/.terraform

for environment in "${environments[@]}"; do
  echo "== $environment"
  root="$work_dir/terraform/environments/$environment"
  cat > "$root/moto_override.tf" <<EOF
provider "aws" {
  access_key                  = "test"
  secret_key                  = "test"
  s3_use_path_style           = true
  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true

  endpoints {
    s3  = "$endpoint"
    iam = "$endpoint"
    sts = "$endpoint"
  }
}
EOF
  terraform -chdir="$root" init -no-color >/dev/null
  terraform -chdir="$root" apply -auto-approve -no-color >/dev/null
  echo "applied"

  prefix="$(sed -n 's/^bucket_name_prefix *= *"\(.*\)"/\1/p' "$root/terraform.tfvars")"
  for purpose in mlflow-artifacts data; do
    bucket="$prefix-$environment-$purpose"
    block="$(aws_moto s3api get-public-access-block --bucket "$bucket" \
      --query 'PublicAccessBlockConfiguration' --output json)"
    python3 - "$bucket" "$block" <<'EOF'
import json, sys
bucket, block = sys.argv[1], json.loads(sys.argv[2])
assert all(block.values()) and len(block) == 4, f"{bucket}: public access not fully blocked: {block}"
EOF
    encryption="$(aws_moto s3api get-bucket-encryption --bucket "$bucket" \
      --query 'ServerSideEncryptionConfiguration.Rules[0].ApplyServerSideEncryptionByDefault.SSEAlgorithm' \
      --output text)"
    [ "$encryption" = "AES256" ] || { echo "$bucket: encryption is $encryption" >&2; exit 1; }
    policy="$(aws_moto s3api get-bucket-policy --bucket "$bucket" --query Policy --output text)"
    python3 - "$bucket" "$policy" <<'EOF'
import json, sys
bucket, policy = sys.argv[1], json.loads(sys.argv[2])
(statement,) = policy["Statement"]
assert statement["Effect"] == "Deny", bucket
assert statement["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}, bucket
EOF
    echo "  $bucket: public access blocked, AES256, TLS required"
  done

  policy_arn="$(aws_moto iam list-policies --scope Local \
    --query "Policies[?PolicyName=='$prefix-$environment-s3-access'].Arn" --output text)"
  [ -n "$policy_arn" ] || { echo "IAM policy missing" >&2; exit 1; }
  attached="$(aws_moto iam list-entities-for-policy --policy-arn "$policy_arn" \
    --query 'length([PolicyRoles,PolicyUsers,PolicyGroups][])' --output text)"
  [ "$attached" = "0" ] || { echo "IAM policy is attached to $attached entities" >&2; exit 1; }
  echo "  IAM policy exists and is attached to nothing"

  # A second plan must change nothing. Moto ignores tags sent with
  # CreateBucket, which the AWS provider uses, so bucket tag changes, and
  # the bucket policy they leave pending, are an emulator gap and allowed;
  # any other change fails.
  terraform -chdir="$root" plan -out=replan.tfplan -no-color >/dev/null
  terraform -chdir="$root" show -json replan.tfplan > "$work_dir/replan.json"
  python3 - "$work_dir/replan.json" <<'EOF'
import json, sys
with open(sys.argv[1]) as plan:
    resource_changes = json.load(plan).get("resource_changes", [])
changes = [
    change for change in resource_changes
    if change["mode"] == "managed" and change["change"]["actions"] != ["no-op"]
]
unexpected = []
for change in changes:
    before = change["change"]["before"] or {}
    after = change["change"]["after"] or {}
    changed = {key for key in set(before) | set(after) if before.get(key) != after.get(key)}
    unknown = change["change"].get("after_unknown") or {}
    is_update = change["change"]["actions"] == ["update"]
    tags_only = (
        change["type"] == "aws_s3_bucket" and is_update and changed <= {"tags", "tags_all"}
    )
    # The bucket "change" defers reading the policy document to apply time,
    # so the policy is unknown in the plan; different known content fails.
    policy_pending = (
        change["type"] == "aws_s3_bucket_policy"
        and is_update
        and changed == {"policy"}
        and unknown.get("policy") is True
    )
    if not (tags_only or policy_pending):
        unexpected.append(f'{change["address"]}: {change["change"]["actions"]} {sorted(changed)}')
if unexpected:
    sys.exit("Second plan is not clean:\n" + "\n".join(unexpected))
print(f"  second plan: no real changes ({len(changes)} caused by the Moto tag gap)")
EOF

  terraform -chdir="$root" destroy -auto-approve -no-color >/dev/null
  remaining="$(aws_moto s3api list-buckets \
    --query "length(Buckets[?starts_with(Name, '$prefix-$environment-')])" --output text)"
  [ "$remaining" = "0" ] || { echo "$remaining buckets left after destroy" >&2; exit 1; }
  echo "  destroyed"
done
echo "All environments applied, checked, and destroyed on Moto."
