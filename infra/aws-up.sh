#!/usr/bin/env bash
# Creates the review app's infrastructure in the owner's AWS account. Everything is named foxelli-* and tagged
# project=foxelli, so aws-down.sh removes exactly what this creates and nothing else.
#   bash infra/aws-up.sh        (needs the AWS CLI signed in, and Docker with the image episode-reviewer:dev built)
set -euo pipefail
export AWS_PAGER="" MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/.."

REGION="${REGION:-eu-north-1}"
INSTANCE_TYPE="${INSTANCE_TYPE:-t3.medium}"
REPO=foxelli-episode-reviewer
ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
ECR="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$REPO"
TAG="Key=project,Value=foxelli"
a() { aws --region "$REGION" "$@"; }

echo "== ECR repository"
a ecr describe-repositories --repository-names "$REPO" >/dev/null 2>&1 || \
  a ecr create-repository --repository-name "$REPO" --tags "$TAG" >/dev/null
a ecr put-lifecycle-policy --repository-name "$REPO" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"keep 3","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":3},"action":{"type":"expire"}}]}' >/dev/null

echo "== Push the image"
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com" >/dev/null
docker tag episode-reviewer:dev "$ECR:latest"
docker push "$ECR:latest" | tail -2

echo "== IAM role for the server (SSM management and ECR read-only)"
if ! aws iam get-role --role-name foxelli-ec2-role >/dev/null 2>&1; then
  aws iam create-role --role-name foxelli-ec2-role --tags "$TAG" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name foxelli-ec2-role --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam attach-role-policy --role-name foxelli-ec2-role --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
fi
if ! aws iam get-instance-profile --instance-profile-name foxelli-ec2-profile >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name foxelli-ec2-profile --tags "$TAG" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name foxelli-ec2-profile --role-name foxelli-ec2-role
  sleep 15                                  # IAM is eventually consistent
fi

echo "== Security group (only ports 80 and 443; no SSH)"
VPC="$(a ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)"
SG="$(a ec2 describe-security-groups --filters Name=group-name,Values=foxelli-web Name=vpc-id,Values="$VPC" --query 'SecurityGroups[0].GroupId' --output text)"
if [ "$SG" = "None" ]; then
  SG="$(a ec2 create-security-group --group-name foxelli-web --description "Foxelli review app: web only" --vpc-id "$VPC" \
        --tag-specifications "ResourceType=security-group,Tags=[{Key=project,Value=foxelli},{Key=Name,Value=foxelli-web}]" --query GroupId --output text)"
  for port in 80 443; do
    a ec2 authorize-security-group-ingress --group-id "$SG" --ip-permissions \
      "IpProtocol=tcp,FromPort=$port,ToPort=$port,IpRanges=[{CidrIp=0.0.0.0/0}],Ipv6Ranges=[{CidrIpv6=::/0}]" >/dev/null
  done
fi

echo "== Elastic IP"
ALLOC="$(a ec2 describe-addresses --filters Name=tag:project,Values=foxelli --query 'Addresses[0].AllocationId' --output text)"
if [ "$ALLOC" = "None" ]; then
  ALLOC="$(a ec2 allocate-address --domain vpc --query AllocationId --output text)"
  a ec2 create-tags --resources "$ALLOC" --tags "$TAG" Key=Name,Value=foxelli-ip
fi
IP="$(a ec2 describe-addresses --allocation-ids "$ALLOC" --query 'Addresses[0].PublicIp' --output text)"
SITE="${IP//./-}.sslip.io"
echo "   $IP  ->  https://$SITE"

echo "== Server start-up script"
UD="$(mktemp)"
{
  echo '#!/bin/bash'; echo 'set -eux'
  cat infra/userdata-head.sh
  echo "cat > /opt/foxelli/docker-compose.yml <<'COMPOSE_EOF'"
  sed "s#__ECR__#$ECR#" infra/docker-compose.server.yml
  echo "COMPOSE_EOF"
  echo "cat > /opt/foxelli/Caddyfile <<'CADDY_EOF'"
  cat Caddyfile
  echo "CADDY_EOF"
  echo "echo 'SITE_ADDRESS=$SITE' > /opt/foxelli/.env"
  cat infra/userdata-tail.sh
} > "$UD"

echo "== Instance ($INSTANCE_TYPE, Ubuntu 24.04)"
AMI="$(a ec2 describe-images --owners 099720109477 --filters "Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*" "Name=state,Values=available" \
      --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)"
SUBNET="$(a ec2 describe-subnets --filters Name=vpc-id,Values="$VPC" Name=availability-zone,Values="${REGION}a" Name=default-for-az,Values=true --query 'Subnets[0].SubnetId' --output text)"
IID="$(a ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --subnet-id "$SUBNET" --security-group-ids "$SG" \
  --iam-instance-profile Name=foxelli-ec2-profile --metadata-options HttpTokens=required,HttpEndpoint=enabled,HttpPutResponseHopLimit=1 \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3,DeleteOnTermination=true}' \
  --tag-specifications "ResourceType=instance,Tags=[{Key=project,Value=foxelli},{Key=Name,Value=foxelli-review-app}]" "ResourceType=volume,Tags=[{Key=project,Value=foxelli}]" \
  --user-data "$(cat "$UD")" --query 'Instances[0].InstanceId' --output text)"
rm -f "$UD"
a ec2 wait instance-running --instance-ids "$IID"
a ec2 associate-address --instance-id "$IID" --allocation-id "$ALLOC" >/dev/null
echo "== Done. instance $IID, https://$SITE (the server needs a few minutes to install Docker and start)"
printf '%s\n' "$IID" "$ALLOC" "$SG" "$SITE" > infra/.deployed
