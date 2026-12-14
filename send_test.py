#!/usr/bin/env python3
"""Fake Cora sender. Usage: send_test.py [live|replay|sim] [hr] [port]
Ctrl+C to stop -> the viewer should switch to NO DATA after 2 s."""
import socket, sys, time, json
mode = sys.argv[1] if len(sys.argv) > 1 else "sim"
hr   = float(sys.argv[2]) if len(sys.argv) > 2 else 72
port = int(sys.argv[3]) if len(sys.argv) > 3 else 9000
prov = {"live": "MEASURED", "replay": "MEASURED", "sim": "SIMULATED"}[mode]
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
t0 = time.time(); nxt = t0
while True:
    now = time.time(); beat = now >= nxt
    if beat: nxt = now + 60.0 / hr
    msg = dict(t=round(now - t0, 3), mode=mode, hr=hr, r_peak=beat, rr_irregularity=0.05,
               quality=0.92, condition="normal", provenance=prov)
    s.sendto(json.dumps(msg).encode(), ("127.0.0.1", port))
    time.sleep(0.05)
try:
    while True:
        ...  # existing loop body
except KeyboardInterrupt:
    print("sender stopped")
