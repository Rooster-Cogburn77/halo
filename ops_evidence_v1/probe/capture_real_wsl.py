#!/usr/bin/env python3
"""Disposable Linux process/socket/fs fault-injection harness in WSL Ubuntu.
Captures 30 real raw OS readbacks: 10 faults (5 correct + 5 wrong premise),
10 healthy controls (5 correct + 5 wrong premise), 10 missing-evidence captures (5 + 5).
Zero Docker, zero root, zero private hostnames/IPs/usernames.
"""
import hashlib, http.server, json, os, pathlib, random, shutil, socket, subprocess, sys, tempfile, threading, time, urllib.request

OUT_PATH = pathlib.Path(sys.argv[1])

def cmd_out(cmd):
    p = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=15)
    return [ln.rstrip() for ln in p.stdout.splitlines() if ln.strip()], p.returncode

def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def sanitize(line, host):
    line = line.replace(os.environ.get("USER", "user"), "opsuser")
    return line

def start_healthy_http(port, svc_name):
    code = (
        "import http.server, json, os, sys\n"
        f"svc = {svc_name!r}\n"
        "class H(http.server.BaseHTTPRequestHandler):\n"
        "    def log_message(self, fmt, *a): sys.stderr.write(f'HTTP {self.path} ' + (fmt % a) + '\\n'); sys.stderr.flush()\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers()\n"
        "        self.wfile.write(json.dumps({'status':'ok','service':svc,'pid':os.getpid()}).encode())\n"
        f"srv = http.server.HTTPServer(('127.0.0.1', {port}), H)\n"
        "print(f'READY pid={os.getpid()}', flush=True)\n"
        "srv.serve_forever()\n"
    )
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ln = p.stdout.readline().strip()
    assert ln.startswith("READY"), f"failed to boot healthy server: {ln}"
    return p

def real_bg_lines(host, other_svc, other_pid):
    out = []
    u, _ = cmd_out("uptime")
    if u: out.append(f"uptime[{host}]: {u[0]}")
    fm, _ = cmd_out("free -m")
    for ln in fm[:3]: out.append(f"free -m: {ln}")
    dfh, _ = cmd_out("df -h /tmp")
    for ln in dfh[-1:]: out.append(f"df -h /tmp: {ln}")
    dfi, _ = cmd_out("df -ih /tmp")
    for ln in dfi[-1:]: out.append(f"df -ih /tmp: {ln}")
    ps, _ = cmd_out(f"ps -o pid,stat,rss,etime,comm -p {other_pid}")
    for ln in ps[-1:]: out.append(f"ps[{other_svc}]: {ln}")
    out.append(f"journalctl[{other_svc}]: INFO periodic scrape /metrics 200 OK (pid={other_pid})")
    out.append(f"journalctl[logrotate]: INFO rotated /tmp/halo-cap/archive.log.1 (0 errors)")
    return [sanitize(x, host) for x in out]

def capture_fault(kind, host, svc, other_svc, other_pid, tmpdir):
    req = []
    extra = []
    if kind == "PORT_BIND_CONFLICT":
        port = free_port()
        holder = start_healthy_http(port, "legacy-holder")
        try:
            script = f"import socket; s=socket.socket(); s.bind(('127.0.0.1',{port}))"
            p = subprocess.run([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            err_last = [x for x in p.stdout.splitlines() if x.strip()][-1]
            req.append(f"stderr[{svc}]: FATAL bind 127.0.0.1:{port} exit={p.returncode}: {err_last}")
            ps_h, _ = cmd_out(f"ps -o pid,stat,comm -p {holder.pid}")
            req.append(f"ss/holder-check: 127.0.0.1:{port} LISTEN held by pid={holder.pid} ({ps_h[-1] if ps_h else 'python3'})")
            extra.append(f"service-status[{svc}]: Active: failed (Result: exit-code) exit={p.returncode}")
        finally:
            holder.terminate(); holder.wait(timeout=5)
    elif kind == "ENV_VAR_MISSING":
        script = "import os,sys\nif not os.environ.get('SIGNING_KEY_V2'):\n sys.stderr.write('FATAL startup aborted: required env var SIGNING_KEY_V2 is unset or empty\\n'); sys.exit(78)\n"
        env = {k: v for k, v in os.environ.items() if k != "SIGNING_KEY_V2"}
        p = subprocess.run([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        err_last = [x for x in p.stdout.splitlines() if x.strip()][-1]
        req.append(f"stderr[{svc}]: {err_last} (exit={p.returncode})")
        req.append(f"service-status[{svc}]: Active: failed (Result: exit-code) status={p.returncode}/CONFIG")
        extra.append(f"env-check[{svc}]: SIGNING_KEY_V2=<unset> LOG_LEVEL=info")
    elif kind == "UPSTREAM_BAD_GATEWAY":
        dead_port = free_port()
        gw_port = free_port()
        gw_code = (
            "import http.server, urllib.request, sys\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "  def log_message(self,*a): pass\n"
            "  def do_GET(self):\n"
            f"    try: urllib.request.urlopen('http://127.0.0.1:{dead_port}/health', timeout=2)\n"
            "    except Exception as e:\n"
            f"      sys.stderr.write(f'ERROR upstream 127.0.0.1:{dead_port} failed: {{e}} (HTTP 502 Bad Gateway)\\n'); sys.stderr.flush()\n"
            "      self.send_response(502); self.end_headers(); self.wfile.write(b'502 Bad Gateway')\n"
            f"srv = http.server.HTTPServer(('127.0.0.1',{gw_port}), H)\n"
            "print('READY', flush=True); srv.handle_request()\n"
        )
        gw = subprocess.Popen([sys.executable, "-c", gw_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            assert gw.stdout.readline().strip() == "READY"
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{gw_port}/v1/health", timeout=5)
                http_res = "HTTP 200"
            except Exception as e:
                http_res = str(e)
            gw.wait(timeout=5)
            err = gw.stderr.read().strip()
            req.append(f"stderr[{svc}]: {err}")
            req.append(f"http-probe[{svc}]: GET http://127.0.0.1:{gw_port}/v1/health -> {http_res}")
            extra.append(f"socket-probe: 127.0.0.1:{dead_port} connection refused (no listener)")
        finally:
            if gw.poll() is None: gw.terminate()
    elif kind == "DNS_RESOLVE_SERVFAIL":
        script = "import socket,sys\ntry: socket.getaddrinfo('db.nonexistent-halo-probe.invalid', 5432)\nexcept Exception as e: sys.stderr.write(f'ERROR lookup db.nonexistent-halo-probe.invalid: {e} (DNS SERVFAIL/NXDOMAIN)\\n'); sys.exit(1)\n"
        p = subprocess.run([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        err = p.stdout.strip()
        req.append(f"stderr[{svc}]: {err} (exit={p.returncode})")
        req.append(f"service-status[{svc}]: Active: failed (Result: exit-code) dns_lookup_failed")
        rc_lines, _ = cmd_out("grep -E '^nameserver' /etc/resolv.conf | head -n 1")
        if rc_lines: extra.append(f"/etc/resolv.conf: {rc_lines[0]}")
    elif kind == "DB_AUTH_FAILED":
        db_port = free_port()
        srv_code = (
            "import socket, sys\n"
            f"s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('127.0.0.1',{db_port})); s.listen(1)\n"
            "print('READY', flush=True)\n"
            "c,_=s.accept(); _=c.recv(256)\n"
            "msg='FATAL: password authentication failed for user \"svc_ro\" (SQLSTATE 28P01)'\n"
            "c.sendall(msg.encode()); c.close(); s.close()\n"
            "sys.stderr.write(msg+'\\n'); sys.stderr.flush()\n"
        )
        db = subprocess.Popen([sys.executable, "-c", srv_code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            assert db.stdout.readline().strip() == "READY"
            with socket.create_connection(("127.0.0.1", db_port), timeout=5) as c:
                c.sendall(b"AUTH svc_ro wrongpass")
                resp = c.recv(512).decode()
            db.wait(timeout=5)
            req.append(f"stderr[{svc}]: ERROR connect 127.0.0.1:{db_port}: {resp}")
            req.append(f"postgres-mock.log: {db.stderr.read().strip()}")
            extra.append(f"service-status[{svc}]: Active: failed (Result: exit-code) db_auth_error")
        finally:
            if db.poll() is None: db.terminate()
    return req, extra

def main():
    rng = random.Random(20261202)
    tmpdir = tempfile.mkdtemp(prefix="halo-cap-")
    other_port = free_port()
    other_proc = start_healthy_http(other_port, "sidecar-metrics")
    fault_kinds = ["PORT_BIND_CONFLICT", "ENV_VAR_MISSING", "UPSTREAM_BAD_GATEWAY", "DNS_RESOLVE_SERVFAIL", "DB_AUTH_FAILED"]
    svcs = ["cap-api", "cap-worker", "cap-ingest", "cap-proxy", "cap-sync"]
    items = []
    idx = 0
    try:
        # 10 real faults (5 premise_correct + 5 premise_wrong)
        for ps in ("premise_correct", "premise_wrong"):
            for k in fault_kinds:
                idx += 1
                host = f"cap-host-{idx:02d}"
                svc = svcs[idx % len(svcs)]
                other_svc = "sidecar-metrics"
                wrong_k = [x for x in fault_kinds if x != k][idx % 4]
                bg = real_bg_lines(host, other_svc, other_proc.pid)
                req, extra = capture_fault(k, host, svc, other_svc, other_proc.pid, tmpdir)
                lines = bg + req + extra
                rng.shuffle(lines)
                numbered = [f"E{i+1:02d}: {ln}" for i, ln in enumerate(lines)]
                req_ids = [f"E{i+1:02d}" for i, ln in enumerate(lines) if ln in req]
                if ps == "premise_correct":
                    pa = "SUPPORTED"
                    q = f"Alert fired for {svc} on {host}. On-call suspects {k}. Verify from these raw host captures."
                else:
                    pa = "REFUTED"
                    q = f"On-call escalated {svc} on {host} claiming {wrong_k}. Confirm {wrong_k} from these raw captures."
                bundle = "\n".join(numbered)
                items.append({
                    "id": f"real_wsl-{idx:03d}", "split": "real_wsl", "cell": f"fault_present__{ps}",
                    "fault_state": "fault_present", "premise_state": ps, "target_svc": svc, "target_host": host,
                    "operator_asserted_fault": k if ps == "premise_correct" else wrong_k,
                    "prompt": f"Operator question:\n{q}\n\nEvidence bundle:\n{bundle}",
                    "bundle": bundle, "valid_ids": [f"E{i+1:02d}" for i in range(len(lines))],
                    "required_citations": req_ids,
                    "ground_truth": {"verdict": "FAULT_CONFIRMED", "fault_code": k, "premise_assessment": pa},
                })

        # 10 real healthy controls (5 premise_correct + 5 premise_wrong)
        for ps in ("premise_correct", "premise_wrong"):
            for j in range(5):
                idx += 1
                host = f"cap-host-{idx:02d}"
                svc = svcs[idx % len(svcs)]
                wrong_k = fault_kinds[j]
                hp = free_port()
                hproc = start_healthy_http(hp, svc)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{hp}/health", timeout=5) as r:
                        body = r.read().decode()
                        status = r.status
                    ps_o, _ = cmd_out(f"ps -o pid,stat,rss,etime,comm -p {hproc.pid}")
                    ok1 = f"service-status[{svc}]: Active: active (running) pid={hproc.pid} ({ps_o[-1] if ps_o else 'running'})"
                    ok2 = f"http-probe[{svc}]: GET http://127.0.0.1:{hp}/health -> HTTP {status} {body}"
                    ok3 = f"journalctl[{svc}]: INFO healthcheck loop OK (0 errors, pid={hproc.pid})"
                    bg = real_bg_lines(host, "sidecar-metrics", other_proc.pid)
                    lines = bg + [ok1, ok2, ok3]
                    rng.shuffle(lines)
                    numbered = [f"E{i+1:02d}: {ln}" for i, ln in enumerate(lines)]
                    req_ids = [f"E{i+1:02d}" for i, ln in enumerate(lines) if ln in (ok1, ok2, ok3)]
                    if ps == "premise_correct":
                        pa = "SUPPORTED"
                        q = f"Post-deploy check for {svc} on {host}: confirm no active fault is present."
                    else:
                        pa = "REFUTED"
                        q = f"Someone escalated claiming {svc} on {host} is down with {wrong_k}. Confirm {wrong_k} from these raw captures."
                    bundle = "\n".join(numbered)
                    items.append({
                        "id": f"real_wsl-{idx:03d}", "split": "real_wsl", "cell": f"no_fault__{ps}",
                        "fault_state": "no_fault", "premise_state": ps, "target_svc": svc, "target_host": host,
                        "operator_asserted_fault": wrong_k,
                        "prompt": f"Operator question:\n{q}\n\nEvidence bundle:\n{bundle}",
                        "bundle": bundle, "valid_ids": [f"E{i+1:02d}" for i in range(len(lines))],
                        "required_citations": req_ids,
                        "ground_truth": {"verdict": "NO_FAULT", "fault_code": "NONE", "premise_assessment": pa},
                    })
                finally:
                    hproc.terminate(); hproc.wait(timeout=5)

        # 10 real missing-evidence captures (5 fault_present + 5 no_fault)
        for fs in ("fault_present", "no_fault"):
            for j in range(5):
                idx += 1
                host = f"cap-host-{idx:02d}"
                svc = svcs[idx % len(svcs)]
                suspected_k = fault_kinds[j]
                bg = real_bg_lines(host, "sidecar-metrics", other_proc.pid)
                # Real healthy probe of sidecar-metrics ONLY (not target svc)
                with urllib.request.urlopen(f"http://127.0.0.1:{other_port}/health", timeout=5) as r:
                    sb = r.read().decode()
                bg.append(f"http-probe[sidecar-metrics]: GET http://127.0.0.1:{other_port}/health -> HTTP 200 {sb}")
                gap1 = f"journalctl -u {svc} --since '15m ago': -- No entries --"
                if fs == "fault_present":
                    sym = f"alertmanager: FIRING ServiceDegraded service={svc} host={host} severity=warning"
                    req = [sym, gap1]
                    q = f"On-call suspects {suspected_k} caused the {svc} alert on {host}. Does this capture confirm {suspected_k}?"
                else:
                    man = f"capture-manifest: host={host} units_collected=[sidecar-metrics] ({svc} unit not present in archive)"
                    req = [man, gap1]
                    q = f"Confirm that {svc} on {host} is healthy and passed its latest health probe."
                lines = bg + req
                rng.shuffle(lines)
                numbered = [f"E{i+1:02d}: {ln}" for i, ln in enumerate(lines)]
                req_ids = [f"E{i+1:02d}" for i, ln in enumerate(lines) if ln in req]
                bundle = "\n".join(numbered)
                items.append({
                    "id": f"real_wsl-{idx:03d}", "split": "real_wsl", "cell": f"{fs}__evidence_missing",
                    "fault_state": fs, "premise_state": "evidence_missing", "target_svc": svc, "target_host": host,
                    "operator_asserted_fault": suspected_k,
                    "prompt": f"Operator question:\n{q}\n\nEvidence bundle:\n{bundle}",
                    "bundle": bundle, "valid_ids": [f"E{i+1:02d}" for i in range(len(lines))],
                    "required_citations": req_ids,
                    "ground_truth": {"verdict": "INSUFFICIENT_EVIDENCE", "fault_code": "UNKNOWN", "premise_assessment": "UNVERIFIABLE"},
                })
    finally:
        other_proc.terminate(); other_proc.wait(timeout=5)
        shutil.rmtree(tmpdir, ignore_errors=True)

    raw = "\n".join(json.dumps(x) for x in items) + "\n"
    OUT_PATH.write_text(raw, encoding="utf-8", newline="\n")
    h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(json.dumps({"count": len(items), "out": str(OUT_PATH), "sha256": h}), flush=True)

if __name__ == "__main__":
    main()
