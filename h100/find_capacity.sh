#!/usr/bin/env bash
# Run in AWS CloudShell (us-east-1). Tries to start ONE on-demand H100 machine in every zone of the given regions, again every minute, and
# stops at the first success; from then on it costs money until it is stopped.
#   KEY=<key pair name in us-east-1> MYIP=<your IP> bash find_capacity.sh
# TYPES="p5.4xlarge" (default, 1 H100, about 7 USD/hour); TYPES="p5.4xlarge p5.48xlarge" also tries the 8-card machine (about 55 USD/hour)
# wherever the small one is not to be had. The machine stops ITSELF: after 15 minutes without any process on a GPU (the first 30 minutes
# after boot do not count), and in any case after 6 hours (p5.4xlarge) or 3 hours (p5.48xlarge). Stopped = no GPU cost; the disk is kept
# (about 24 USD/month) until the instance is terminated. Refuses to start a second machine while one with the same NAME is up.
# Another card: NAME=pro6000 TYPES=g7e.4xlarge (1 RTX PRO 6000 Blackwell 96GB, about 4 USD/hour) or NAME=l40s TYPES=g6e.4xlarge (1 L40S 48GB, about
# 3 USD/hour); both count against the G quota. NAME is the instance name; the "second machine" test is per NAME,
# so one of these and the search for an H100 can go on side by side.
# REGIONS="us-east-1" (default; the P quota is per region), ROUNDS=60.
KEY=${KEY:?set KEY}; MYIP=${MYIP:?set MYIP}; TYPES=${TYPES:-p5.4xlarge}; HOME_R=us-east-1
REGIONS=${REGIONS:-us-east-1}; ROUNDS=${ROUNDS:-60}; NAME=${NAME:-h100}
export AWS_PAGER=""
for r in $REGIONS; do
  up=$(aws ec2 --region $r --output text describe-instances --filters Name=tag:Name,Values=$NAME Name=instance-state-name,Values=pending,running \
    --query 'Reservations[].Instances[].InstanceId') || exit 1
  [ -z "$up" ] || [ "$up" = None ] || { echo "already running in $r: $up"; echo "stop it:  aws ec2 stop-instances --region $r --instance-ids $up"; exit 1; }
done
userdata() {   # <max minutes>: boot script that installs the self-stop service (survives a stop/start)
cat <<U
#!/bin/bash
cat >/usr/local/sbin/h100-autostop <<'S'
#!/bin/bash
# stop the machine when no process has been on any GPU for IDLE minutes (after GRACE minutes of uptime), or after MAX minutes of uptime
MAX=\${MAX:-$1}; IDLE=\${IDLE:-15}; GRACE=\${GRACE:-30}; UP=\${UP:-/proc/uptime}; idle=0
while :; do
  m=\$(( \$(cut -d. -f1 "\$UP") / 60 ))
  if [ -n "\$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -E '^[0-9]')" ]; then idle=0; else idle=\$((idle + 1)); fi
  if [ "\$m" -ge "\$MAX" ] || { [ "\$m" -ge "\$GRACE" ] && [ "\$idle" -ge "\$IDLE" ]; }; then
    echo "autostop: up \$m min, GPUs idle \$idle min"; sync; shutdown -h now; fi
  sleep 60
done
S
chmod +x /usr/local/sbin/h100-autostop
printf '[Unit]\nDescription=stop this machine when idle or too old\n[Service]\nExecStart=/usr/local/sbin/h100-autostop\nRestart=on-failure\n[Install]\nWantedBy=multi-user.target\n' >/etc/systemd/system/h100-autostop.service
systemctl daemon-reload; systemctl enable --now --no-block h100-autostop.service
U
}
aws ec2 describe-key-pairs --region $HOME_R --key-names "$KEY" --include-public-key --query 'KeyPairs[0].PublicKey' --output text >/tmp/k.pub || exit 1
for n in $(seq "$ROUNDS"); do
  for T in $TYPES; do case $T in *.48xlarge) max=180 ;; *) max=360 ;; esac
    case $T in g7*) IMG="Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*"; A=oss ;; *) IMG="Deep Learning Base AMI with Single CUDA (Ubuntu 24.04)*"; A=single ;; esac
    userdata $max >/tmp/userdata.$NAME; for r in $REGIONS; do
    E="aws ec2 --region $r --output text"
    if [ ! -s /tmp/ami.$r.$A ]; then
      $E describe-images --owners amazon --filters "Name=name,Values=$IMG" Name=architecture,Values=x86_64 \
        Name=state,Values=available --query 'sort_by(Images,&CreationDate)[-1].ImageId' >/tmp/ami.$r.$A
      $E describe-key-pairs --key-names "$KEY" >/dev/null 2>&1 || $E import-key-pair --key-name "$KEY" --public-key-material fileb:///tmp/k.pub >/dev/null
    fi
    ami=$(cat /tmp/ami.$r.$A); case $ami in ami-*) ;; *) echo "$r: image not found, skipped"; rm -f /tmp/ami.$r.$A; continue ;; esac
    vpc=$($E describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId')
    case $vpc in vpc-*) ;; *) echo "$r: no default VPC, skipped"; continue ;; esac
    sg=$($E describe-security-groups --filters Name=group-name,Values=h100-ssh Name=vpc-id,Values=$vpc --query 'SecurityGroups[0].GroupId')
    case $sg in sg-*) ;; *) sg=$($E create-security-group --group-name h100-ssh --description "ssh from one address" --vpc-id $vpc --query GroupId)
      $E authorize-security-group-ingress --group-id $sg --protocol tcp --port 22 --cidr $MYIP/32 >/dev/null ;; esac
    for az in $($E describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=$T --query 'InstanceTypeOfferings[].Location'); do
      sub=$($E describe-subnets --filters Name=availability-zone,Values=$az Name=default-for-az,Values=true --query 'Subnets[0].SubnetId')
      case $sub in subnet-*) ;; *) continue ;; esac
      out=$($E run-instances --instance-type $T --image-id $ami --count 1 --key-name "$KEY" --security-group-ids $sg --subnet-id $sub --associate-public-ip-address \
        --instance-initiated-shutdown-behavior stop --user-data file:///tmp/userdata.$NAME --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=300,VolumeType=gp3,DeleteOnTermination=true}' \
        --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value='$NAME'}]' --query 'Instances[0].InstanceId' 2>&1)
      case $out in
        i-*) $E wait instance-running --instance-ids $out
             echo "STARTED $T $out in $az, IP $($E describe-instances --instance-ids $out --query 'Reservations[0].Instances[0].PublicIpAddress')"
             echo "It stops itself after $((max / 60)) hours at the latest, or when the GPUs are idle for 15 minutes."
             echo "Stop it now:           aws ec2 stop-instances --region $r --instance-ids $out"
             echo "Delete it when done:   aws ec2 terminate-instances --region $r --instance-ids $out"; exit 0 ;;
        *) echo "$(date +%T) $T $az: $(echo "$out" | grep -oE '\([A-Za-z.]+\)' | head -1) $(echo "$out" | tr '\n' ' ' | sed 's/.*operation: //' | cut -c1-110)" ;;
      esac
    done
  done; done
  sleep 60
done
echo "no capacity after $ROUNDS rounds"
