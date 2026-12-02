cd /opt/foxelli
docker compose pull
docker compose up -d
echo "foxelli app started" > /var/log/foxelli-bootstrap.done
