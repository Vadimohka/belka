"""Belka chat lifecycle tests. No downloads, checkpoints, training or external service."""
import asyncio
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('belka_web_sessions', ROOT/'ops/nanochat_fork/scripts/chat_web.py')
web = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = web
SPEC.loader.exec_module(web)
REQUEST = {'messages': [{'role': 'user', 'content': 'Вітаю!'}]}


class Stub:
    model = SimpleNamespace(config=SimpleNamespace(sequence_len=32))

    def render_conversation(self, body, max_tokens=None):
        return [1], []

    def get_bos_token_id(self):
        return 0

    def encode_special(self, token):
        return {'<|assistant_start|>': 2, '<|assistant_end|>': 3}[token]

    def generate(self, *args, **kwargs):
        yield [3], [1]


def application(engine=None, **options):
    return web.create_app(web.Settings(**options), [web.Worker(0, 'cpu', engine or Stub(), Stub())])


def test_server_requires_authentication_before_parsing_or_reading_the_body():
    with TestClient(application(api_key='test')) as client:
        malformed = {'content': b'{{', 'headers': {'Content-Type': 'application/json'}}
        for path in ('/chat/budget', '/chat/completions'):
            assert client.post(path, **malformed).status_code == 401
            assert client.post(path, content=b'x' * 262145).status_code == 401
        auth = [('Authorization', 'Bearer test')]
        assert client.get('/stats', headers=auth * 2).status_code == 401
        assert client.get('/stats', headers=auth).status_code == 200
        assert client.get('/health').status_code == 200


@pytest.mark.parametrize('bad_value', ['true', 'NaN', '1e500', '"private"'])
def test_invalid_settings_do_not_echo_the_request_or_raise_500(bad_value):
    with TestClient(application()) as client:
        body = '{"messages":[{"role":"user","content":"private"}],"temperature":' + bad_value + '}'
        response = client.post('/chat/completions', content=body, headers={'Content-Type': 'application/json'})
        assert response.status_code == 422
        assert 'private' not in response.text
        assert client.get('/health').json()['available_workers'] == 1


def test_browser_policy_matches_the_shipped_script_and_uses_a_fresh_nonce():
    with TestClient(application(api_key='private-secret')) as client:
        first, second = client.get('/'), client.get('/')
        for response in (first, second):
            policy = response.headers['Content-Security-Policy']
            nonce = re.search(r'<script nonce="([^"]+)">', response.text).group(1)
            assert f"script-src 'nonce-{nonce}'" in policy
            assert "frame-ancestors 'none'" in policy
            assert 'private-secret' not in response.text
            assert '<html lang="be">' in response.text
            assert 'localStorage' not in response.text and 'sessionStorage' not in response.text
            assert 'innerHTML' not in response.text
        assert first.text != second.text


def test_no_success_metadata_for_empty_generation():
    with TestClient(application()) as client:
        response = client.post('/chat/completions', json=REQUEST)
        assert json.loads(response.text.removeprefix('data: ')) == {'done': True, 'error': 'empty response'}
        assert client.get('/health').json()['available_workers'] == 1


def test_disconnect_before_stream_start_releases_lease_without_starting_inference():
    async def simulate():
        app = application()
        scope = {'type': 'http', 'method': 'POST', 'path': '/chat/completions',
                 'headers': [(b'content-type', b'application/json')], 'query_string': b'',
                 'asgi': {'version': '3.0', 'spec_version': '2.4'}}

        async def receive():
            return {'type': 'http.request', 'body': json.dumps(REQUEST).encode()}

        async def send(message):
            assert message['type'] == 'http.response.start'
            assert message['status'] == 200
            assert app.state.available.empty()
            raise asyncio.CancelledError

        async with app.router.lifespan_context(app):
            with pytest.raises(asyncio.CancelledError):
                await app(scope, receive, send)
            assert app.state.available.qsize() == 1

    asyncio.run(simulate())


def test_timed_out_inference_keeps_lease_until_engine_exits():
    release = threading.Event()

    class Blocked(Stub):
        def generate(self, *args, **kwargs):
            release.wait(timeout=4)
            yield [3], [1]

    with TestClient(application(Blocked(), generation_timeout=.1, acquire_timeout=.03)) as client:
        try:
            response = client.post('/chat/completions', json=REQUEST)
            assert 'generation timeout' in response.text
            assert client.get('/health').json()['available_workers'] == 0
            assert client.post('/chat/completions', json=REQUEST).status_code == 503
        finally:
            release.set()


def test_browser_handles_mixed_sse_boundaries_and_rejects_late_or_broken_frames():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required to execute the shipped parser')
    script = r"""
const fs=require('fs'), vm=require('vm'), assert=require('node:assert/strict');
const html=fs.readFileSync('ops/nanochat_fork/nanochat/ui.html', 'utf8');
const start=html.indexOf('        async function readSSE(');
const end=html.indexOf('        chatInput.addEventListener', start);
const c=vm.createContext({TextDecoder});
vm.runInContext(html.slice(start, end), c);
let seen=0;
function parse(wire) {
  const bytes=new TextEncoder().encode(wire);
  let i=0;
  return c.readSSE({
    read:async()=>i<bytes.length?{value:bytes.slice(i,++i),done:false}:{done:true},
    cancel:async()=>{}
  },()=>{},()=>{seen++;});
}
(async()=>{
  const text=': heartbeat\r\ndata: {"token":\rdata: "Вітаю!"}\r\r';
  const done='data: {"done":true,"generation":{"seed":0}}\n\n';
  assert.equal(await parse(text+done),'Вітаю!');
  for(const payload of [text+done+done,text+done+text,text+done+'data: {',
                          text+'data: {"done":true,"error":""}\n\n',
                          'event: error\ndata: {"token":"x"}\n\n'+done,
                          'data: {"token":"\\ud800"}\n\n'+done]) {
    await assert.rejects(parse(payload));
  }
  assert.equal(seen,1);
})().catch(err=>{console.error(err); process.exitCode=1;});
"""
    subprocess.run([node, '-e', script], cwd=ROOT, timeout=15, check=True)
