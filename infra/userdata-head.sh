export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y docker.io docker-compose-v2 amazon-ecr-credential-helper unattended-upgrades
systemctl enable --now docker
# 2 GiB of swap as a safety net for the peak of a long episode
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
# Pull from ECR with the instance role: no credentials are stored on the server
mkdir -p /root/.docker
echo '{"credsStore":"ecr-login"}' > /root/.docker/config.json
mkdir -p /opt/foxelli
