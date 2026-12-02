#!/usr/bin/env bash
# Redeploys a new image to the running server: build locally first (docker build -t episode-reviewer:dev .),
# then run this. It pushes to ECR and tells the server to pull and restart through AWS Systems Manager.
set -euo pipefail
export AWS_PAGER="" MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/.."
REGION="${REGION:-eu-north-1}"
ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
ECR="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/foxelli-episode-reviewer"
IID="$(sed -n 1p infra/.deployed)"

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com" >/dev/null
docker tag episode-reviewer:dev "$ECR:latest"
docker push "$ECR:latest" | tail -1
CMD="$(aws ssm send-command --region "$REGION" --instance-ids "$IID" --document-name AWS-RunShellScript --comment "foxelli redeploy" \
  --parameters 'commands=["cd /opt/foxelli && docker compose pull app && docker compose up -d && docker image prune -f"]' --query Command.CommandId --output text)"
for _ in $(seq 1 60); do
  S="$(aws ssm get-command-invocation --region "$REGION" --command-id "$CMD" --instance-id "$IID" --query Status --output text 2>/dev/null || echo Pending)"
  case "$S" in Success) echo "redeployed"; exit 0;; Failed|Cancelled|TimedOut) echo "redeploy $S"; exit 1;; esac
  sleep 5
done
echo "redeploy still running"
