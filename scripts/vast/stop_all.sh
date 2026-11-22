#!/usr/bin/env bash
# Stop training + Ray + env workers. (pkill -f patterns are built so they never match this shell.)
pkill -f "verl[.]trainer[.]main_ppo" || true
ray stop --force > /dev/null 2>&1 || true
pkill -f "tiny_eyes[.]server|tiny_eyes[.]pool" || true
sleep 2
echo "stopped"
