#!/usr/bin/env bash
# Print the current SSH endpoints of our vast.ai instances (address changes after restarts).
# Uses the API key stored by the vastai CLI; never prints it.
K=$(cat ~/.config/vastai/vast_api_key)
curl -s -m 20 -H "Authorization: Bearer $K" "https://console.vast.ai/api/v1/instances/" | python3 -c '
import sys, json
for i in json.load(sys.stdin).get("instances", []):
    p = ((i.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort")
    ident, status, ip = i["id"], i.get("actual_status"), i.get("public_ipaddr")
    host, port, cost = i.get("ssh_host"), i.get("ssh_port"), i.get("dph_total") or 0
    print(f"{ident} {status}  direct: ssh -p {p} root@{ip}  proxy: ssh -p {port} root@{host}  ${cost:.3f}/h")'
