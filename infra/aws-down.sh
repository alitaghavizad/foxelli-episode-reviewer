#!/usr/bin/env bash
# Removes everything aws-up.sh created (all named foxelli-*, tagged project=foxelli). Does not touch other resources.
set -uo pipefail
export AWS_PAGER="" MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/.."
REGION="${REGION:-eu-north-1}"
a() { aws --region "$REGION" "$@"; }

IID="$(a ec2 describe-instances --filters Name=tag:project,Values=foxelli Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId' --output text)"
if [ -n "$IID" ]; then a ec2 terminate-instances --instance-ids $IID >/dev/null; a ec2 wait instance-terminated --instance-ids $IID; fi
for alloc in $(a ec2 describe-addresses --filters Name=tag:project,Values=foxelli --query 'Addresses[].AllocationId' --output text); do
  a ec2 release-address --allocation-id "$alloc"
done
for sg in $(a ec2 describe-security-groups --filters Name=group-name,Values=foxelli-web --query 'SecurityGroups[].GroupId' --output text); do
  a ec2 delete-security-group --group-id "$sg"
done
aws iam remove-role-from-instance-profile --instance-profile-name foxelli-ec2-profile --role-name foxelli-ec2-role 2>/dev/null
aws iam delete-instance-profile --instance-profile-name foxelli-ec2-profile 2>/dev/null
for p in arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly; do
  aws iam detach-role-policy --role-name foxelli-ec2-role --policy-arn "$p" 2>/dev/null
done
aws iam delete-role --role-name foxelli-ec2-role 2>/dev/null
a ecr delete-repository --repository-name foxelli-episode-reviewer --force >/dev/null 2>&1
rm -f infra/.deployed
echo "foxelli resources removed"
