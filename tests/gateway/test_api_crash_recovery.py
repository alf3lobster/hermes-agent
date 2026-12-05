"""SIGKILL recovery exercises authenticated HTTP on ordinary fresh daemons."""
import asyncio
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sqlite3
import threading

import aiohttp

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, Model
from tests.waiting import async_wait_until


class CrashModel(Model):
    """Model barrier that accepts authority-decorated canonical input."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if body.get('messages'):
            self.server.requests.append(body)
        text = next((m.get('content', '') for m in reversed(body.get('messages', []))
                     if m['role'] == 'user'), '')
        if 'BLOCK_STARTED' in str(text):
            self.server.blocked.set()
            self.server.release.wait(60)
        message = {'role': 'assistant', 'content': 'RECOVERY_ACK_' + str(text)}
        payload = json.dumps({
            'id': 'local',
            'choices': [{'index': 0, 'message': message, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15},
        }).encode()
        kind = 'application/json'
        if body.get('stream'):
            payload = ('data: ' + json.dumps({
                'id': 'local',
                'choices': [{'index': 0, 'delta': message, 'finish_reason': 'stop'}],
            }) + '\n\ndata: [DONE]\n\n').encode()
            kind = 'text/event-stream'
        try:
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


def test_api_crash_queue_and_identified_result_retry(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700); user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), CrashModel)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{peer.server_port}/v1'
    cfg = {'model': {'provider': 'custom', 'default': 'local-wire-stub', 'base_url': base},
           'gateway': {'platforms': {'api_server': {'enabled': True, 'port': port, 'host': '127.0.0.1'}}, 'multiplex_profiles': False},
           'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    env = {**child_env(), **{k: os.environ[k] for k in ('TIRITH_ENABLED',) if k in os.environ}}
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, API_SERVER_KEY='ordinary-daemon-owned-secret',
               API_SERVER_ENABLED='true', API_SERVER_PORT=str(port), PYTHONUNBUFFERED='1')
    url = f'http://127.0.0.1:{port}/v1'
    headers = {'Authorization': 'Bearer ordinary-daemon-owned-secret'}
    runs = {}
    pids, epochs = [], []

    def rows():
        # Canonical OpenAI-compat identities are ``chat:<auth namespace>:<Idempotency-Key>``;
        # index them by the client key so the assertions stay about admission status.
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            return {('chat:' + rid.rsplit(':', 1)[1] if rid.startswith('chat:') else rid): status
                    for rid, status in db.execute('SELECT request_id,status FROM session_admissions')}

    async def run(client, name, text, session=None):
        body = {'input': text}
        if session is not None:
            body['session_id'] = session
        async with client.post(url + '/runs', json=body,
                               headers={'Idempotency-Key': name}) as response:
            data = await response.json()
            assert response.status == 202, data
            if name in runs:
                assert runs[name] == data['run_id'] and data['replayed'], data
            runs[name] = data['run_id']
            return data

    async def first():
        async with aiohttp.ClientSession(headers=headers) as client:
            # A header-selected chat session can reuse retained history. A fresh /runs
            # request gets its canonical run-id session and must reach the model barrier.
            await run(client, 'started', 'BLOCK_STARTED')
            assert await asyncio.to_thread(peer.blocked.wait, 15)
            await run(client, 'follower', 'NEVER_REPLAY', runs['started'])
            await run(client, 'safe', 'SAFE_QUEUE', 'safe')
            assert rows()[runs['safe']] == 'queued'
            assert rows()[runs['follower']] == 'queued'

    async def restarted():
        async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=8)) as client:
            await async_wait_until(lambda: rows()[runs['safe']] == 'terminal', timeout=20, interval=.05,
                                   what='the recovered safe run to settle')
            assert rows()[runs['started']] == 'unknown' and rows()[runs['follower']] == 'queued', rows()
            unknown = await run(client, 'started', 'BLOCK_STARTED')
            assert unknown['status'] == 'unknown', unknown
            before = len(peer.requests)
            await run(client, 'safe', 'SAFE_QUEUE', 'safe')
            async with client.get(url + '/runs/' + runs['safe']) as response:
                result = await response.json()
                assert result['status'] == 'completed' and 'SAFE_QUEUE' in result['output'], result
            assert len(peer.requests) == before
            # A new identified chat submission executes once; retry after another SIGKILL
            # must use retained results, independent of delivery format.
            body = {'messages': [{'role': 'user', 'content': 'RESULT_ONCE'}]}
            hs = {'X-Hermes-Session-Id': 'result', 'Idempotency-Key': 'result-once'}
            async with client.post(url + '/chat/completions', json=body, headers=hs) as response:
                reply = await response.json()
                assert response.status == 200 and 'RESULT_ONCE' in reply['choices'][0]['message']['content'], reply
            assert rows()['chat:result-once'] == 'terminal'

    try:
        with daemon(root, home, env, barrier=True, fixture='api_recovery_daemon.py') as (proc, desc):
            pids.append(proc.pid); epochs.append(desc['authority_epoch'])
            asyncio.run(first())
            proc.kill(); proc.wait(timeout=10)
        peer.release.set()
        for _ in range(2):
            with daemon(root, home, env, barrier=False) as (proc, desc):
                pids.append(proc.pid); epochs.append(desc['authority_epoch'])
                asyncio.run(restarted())
                proc.kill(); proc.wait(timeout=10)
        texts = [next((m.get('content', '') for m in reversed(req['messages']) if m['role'] == 'user'), '') for req in peer.requests]
        assert sum('SAFE_QUEUE' in str(t) for t in texts) == 1, texts
        assert sum('RESULT_ONCE' in str(t) for t in texts) == 1, texts
        assert sum('BLOCK_STARTED' in str(t) for t in texts) == 1 \
            and not any('NEVER_REPLAY' in str(t) for t in texts), texts
        assert epochs == sorted(set(epochs)) and len(set(pids)) == 3
        print(json.dumps({'pids': pids, 'epochs': epochs, 'rows': rows(), 'inference_texts': texts}))
    finally:
        peer.release.set(); peer.shutdown(); peer.server_close()
