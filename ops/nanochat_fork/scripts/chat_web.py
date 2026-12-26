#!/usr/bin/env python3
"""Local-first Belka streaming server. Importing it never loads a model.

Public binding requires BELKA_API_KEY and a TLS reverse proxy. Generation runs
outside the event loop; disconnected/timed-out workers remain leased until their
producer exits. A stuck device call cannot be killed safely from Python.
"""
from __future__ import annotations
import argparse
import asyncio
import hmac
import json
import os
import queue
import secrets
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Settings:
    num_gpus: int = 1
    source: str = 'sft'
    model_tag: str | None = None
    step: int | None = None
    device_type: str = ''
    temperature: float = .8
    top_k: int = 50
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    repetition_window: int = 64
    max_tokens: int = 512
    host: str = '127.0.0.1'
    port: int = 8000
    acquire_timeout: float = 2.0
    generation_timeout: float = 120.0
    api_key: str = ''

    def validate(self):
        import math
        if self.api_key and (not self.api_key.isascii() or not self.api_key.isprintable()
                             or self.api_key.strip() != self.api_key):
            raise ValueError('BELKA_API_KEY must be printable ASCII without surrounding spaces')
        if self.host not in ('127.0.0.1','localhost','::1') and not self.api_key:
            raise ValueError('public binding requires BELKA_API_KEY and a TLS reverse proxy')
        if self.num_gpus < 1 or not 1 <= self.port <= 65535:
            raise ValueError('invalid worker count or port')
        for value in (self.temperature,self.acquire_timeout,self.generation_timeout):
            if not math.isfinite(value): raise ValueError('non-finite settings')
        if not 0 <= self.temperature <= 2 or not 0 <= self.top_k <= 200 or not 1 <= self.max_tokens <= 4096:
            raise ValueError('invalid sampling defaults')
        for value, low, high in ((self.min_p, 0, 1), (self.repetition_penalty, 1, 2)):
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError('invalid experimental sampling defaults')
        if type(self.repetition_window) is not int or not 1 <= self.repetition_window <= 512:
            raise ValueError('invalid repetition window')
        if self.acquire_timeout <= 0 or self.generation_timeout <= 0:
            raise ValueError('timeouts must be positive')


@dataclass
class Worker:
    gpu_id: int
    device: Any
    engine: Any
    tokenizer: Any
    model_info: dict[str, Any] | None = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    role: Literal['user','assistant','system']
    content: str = Field(min_length=1,max_length=8000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    messages: list[ChatMessage] = Field(min_length=1,max_length=500)
    temperature: float | None = Field(default=None,ge=0,le=2,allow_inf_nan=False,strict=True)
    top_k: int | None = Field(default=None,ge=0,le=200,strict=True)
    max_tokens: int | None = Field(default=None,ge=1,le=4096,strict=True)
    seed: int | None = Field(default=None,ge=0,lt=2**31,strict=True)
    min_p: float | None = Field(default=None,ge=0,le=1,allow_inf_nan=False,strict=True)
    repetition_penalty: float | None = Field(default=None,ge=1,le=2,allow_inf_nan=False,strict=True)
    repetition_window: int | None = Field(default=None,ge=1,le=512,strict=True)
    stream: bool = True  # compatibility: this endpoint always returns SSE
    model: str | None = Field(default=None, min_length=1, max_length=200)


def validate_chat_request(body):
    messages = body.messages
    offset = int(messages[0].role == 'system')
    if offset == len(messages) or len(messages[offset:]) % 2 != 1:
        raise HTTPException(400,'conversation must end with a user message')
    if sum(len(m.content) for m in messages) > 32000:
        raise HTTPException(400,'conversation is too long')
    for i,m in enumerate(messages):
        if not m.content.strip(): raise HTTPException(400,'empty message')
        try: m.content.encode('utf-8')
        except UnicodeError: raise HTTPException(400,'invalid Unicode') from None
        if i >= offset and m.role != ('user' if (i-offset)%2==0 else 'assistant'):
            raise HTTPException(400,'message roles must alternate')


class BoundedBody:
    """Authenticate before consuming input. Bound actual bytes, including chunked requests."""
    def __init__(self, app, limit=262144, api_key=''):
        self.app, self.limit = app, limit
        self.expected = ('Bearer ' + api_key).encode('ascii') if api_key else None

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        post = scope['method'] == 'POST'
        if self.expected and (post or scope['path'].rstrip('/').endswith('/stats')):
            credentials = [v for k, v in scope['headers'] if k.lower() == b'authorization']
            if len(credentials) != 1 or not hmac.compare_digest(credentials[0], self.expected):
                response = JSONResponse({'detail': 'authentication required'}, 401,
                                        headers={'WWW-Authenticate': 'Bearer', 'Cache-Control': 'no-store'})
                return await response(scope, receive, send)
        if not post:
            return await self.app(scope, receive, send)
        chunks = bytearray()
        while True:
            message=await receive()
            if message['type']=='http.disconnect': return
            body = message.get('body', b'')
            if len(chunks) + len(body) > self.limit:
                await send({'type':'http.response.start','status':413,'headers':[]})
                await send({'type':'http.response.body','body':b'request body too large'})
                return
            chunks.extend(body)
            if not message.get('more_body'): break
        pending=True
        async def replay():
            nonlocal pending
            if pending:
                pending=False
                return {'type':'http.request','body':bytes(chunks),'more_body':False}
            return await receive()
        await self.app(scope,replay,send)


class GenerationResponse(StreamingResponse):
    """Cover disconnects during response headers and while the ASGI send is blocked."""
    def __init__(self, stream, producer, cancel, release):
        super().__init__(stream, media_type='text/event-stream',
                         headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})
        self.producer, self.cancel, self.release = producer, cancel, release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.cancel.set()
            # If no producer ever started, nobody else can return this worker.
            # Once started, even after a timeout, the producer owns the lease.
            if self.producer.ident is None:
                self.release()


def load_workers(settings):
    import torch
    from nanochat.common import autodetect_device_type, compute_init
    from nanochat.checkpoint_manager import load_model
    from nanochat.engine import Engine
    kind=settings.device_type or autodetect_device_type()
    if settings.num_gpus>1 and kind!='cuda': raise ValueError('multiple replicas require CUDA')
    compute_init(kind)
    workers=[]
    for index in range(settings.num_gpus):
        device=torch.device(f'cuda:{index}' if kind=='cuda' else kind)
        model,tok,meta=load_model(settings.source,device,phase='eval',model_tag=settings.model_tag,step=settings.step)
        # Do not expose checkpoint paths or arbitrary training metadata to clients.
        step=meta.get('step') if isinstance(meta,dict) else None
        if type(step) is not int or step < 0: step=settings.step
        info=dict(source=settings.source,model_tag=settings.model_tag,step=step)
        workers.append(Worker(index,device,Engine(model,tok),tok,info))
    return workers


def create_app(settings=None,workers=None):
    settings=settings or Settings(api_key=os.environ.get('BELKA_API_KEY',''))
    settings.validate()
    @asynccontextmanager
    async def lifespan(app):
        loaded=list(workers) if workers is not None else await asyncio.to_thread(load_workers,settings)
        if not loaded: raise ValueError('no inference workers')
        app.state.workers=loaded;app.state.available=asyncio.Queue(maxsize=len(loaded))
        for worker in loaded: app.state.available.put_nowait(worker)
        yield
    app=FastAPI(lifespan=lifespan)
    app.add_middleware(BoundedBody, api_key=settings.api_key)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # FastAPI normally echoes invalid input, including prompts and NaN values.
        return JSONResponse({'detail': 'invalid request'}, 422, headers={'Cache-Control': 'no-store'})

    @app.get('/')
    def root():
        nonce = secrets.token_urlsafe(24)
        ui = (Path(__file__).resolve().parents[1] / 'nanochat/ui.html').read_text(encoding='utf-8')
        return HTMLResponse(ui.replace('<script>', f'<script nonce="{nonce}">'), headers={
            'Cache-Control': 'no-store',
            'Content-Security-Policy': (
                "default-src 'none'; connect-src 'self'; img-src 'self'; style-src 'unsafe-inline'; "
                f"script-src 'nonce-{nonce}'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
            ),
            'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer',
        })

    @app.get('/logo.svg')
    async def logo():
        return FileResponse(Path(__file__).resolve().parents[1]/'nanochat/logo.svg',media_type='image/svg+xml')
    @app.get('/health')
    async def health():
        loaded=getattr(app.state,'workers',[])
        return dict(status='ok',ready=bool(loaded),num_gpus=len(loaded),available_workers=app.state.available.qsize() if loaded else 0)
    @app.get('/stats')
    async def stats():
        return dict(total_workers=len(app.state.workers),available_workers=app.state.available.qsize())
    def prompt_budget(body, worker):
        validate_chat_request(body)
        if body.model and body.model not in {'be-local', settings.model_tag}:
            raise HTTPException(400, 'requested model does not match the loaded checkpoint')
        tok = worker.tokenizer
        ids, _ = tok.render_conversation({'messages':[m.model_dump() for m in body.messages]}, max_tokens=None)
        ids.append(tok.encode_special('<|assistant_start|>'))
        context = worker.engine.model.config.sequence_len
        remaining = context-len(ids)
        if remaining < 1:
            raise HTTPException(400, 'prompt fills the model context; start a new conversation or shorten it')
        maximum = body.max_tokens if body.max_tokens is not None else min(settings.max_tokens, remaining)
        if maximum > remaining:
            raise HTTPException(400, 'prompt plus completion exceeds model context')
        return ids, maximum, context
    @app.post('/chat/budget')
    async def budget(body:ChatRequest):
        # All replicas are checked; use the smallest available context budget.
        values = [prompt_budget(body, worker) for worker in app.state.workers]
        return dict(prompt_tokens=max(len(v[0]) for v in values),
                    max_tokens=min(v[1] for v in values), context_tokens=min(v[2] for v in values))
    @app.post('/chat/completions')
    async def chat(body:ChatRequest):
        validate_chat_request(body)
        try: worker=await asyncio.wait_for(app.state.available.get(),settings.acquire_timeout)
        except asyncio.TimeoutError: raise HTTPException(503,'all workers are busy') from None
        try:
            tok=worker.tokenizer
            ids,maximum,_=prompt_budget(body,worker)
        except BaseException:
            app.state.available.put_nowait(worker);raise
        generation=dict(
            seed=body.seed if body.seed is not None else secrets.randbelow(2**31),
            temperature=body.temperature if body.temperature is not None else settings.temperature,
            top_k=body.top_k if body.top_k is not None else settings.top_k,
            min_p=body.min_p if body.min_p is not None else settings.min_p,
            repetition_penalty=body.repetition_penalty if body.repetition_penalty is not None else settings.repetition_penalty,
            repetition_window=body.repetition_window if body.repetition_window is not None else settings.repetition_window,
            max_tokens=maximum)
        model_info=worker.model_info or dict(source=settings.source,model_tag=settings.model_tag,step=settings.step)
        loop = asyncio.get_running_loop()
        cancel = threading.Event()
        chunks = queue.Queue(maxsize=16)
        deadline = time.monotonic() + settings.generation_timeout

        def release():
            app.state.available.put_nowait(worker)

        def offer(item):
            while not cancel.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    chunks.put(item, timeout=min(.1, remaining))
                    return True
                except queue.Full:
                    continue
            return False

        def producer():
            try:
                accumulated, last = [], ''
                stop = (tok.get_bos_token_id(), tok.encode_special('<|assistant_end|>'))
                for column, _ in worker.engine.generate(ids, num_samples=1, **generation):
                    if cancel.is_set() or time.monotonic() >= deadline:
                        return
                    token = column[0]
                    if token in stop:
                        break
                    accumulated.append(token)
                    text = tok.decode(accumulated)
                    if text.endswith('\ufffd'):
                        continue  # wait for the remaining UTF-8 bytes
                    if not text.startswith(last):
                        raise ValueError('non-monotonic token decoding')
                    delta, last = text[len(last):], text
                    if delta and not offer({'token': delta, 'gpu': worker.gpu_id}):
                        return
                if not last.strip():
                    offer({'error': 'empty response', 'done': True})
                else:
                    offer({'done': True, 'generation': generation, 'model': model_info})
            except Exception:
                # Never log request text, model output, credentials or raw exception payload.
                offer({'error': 'generation failed', 'done': True})
            finally:
                try:
                    loop.call_soon_threadsafe(release)
                except RuntimeError:
                    pass  # event loop already closed during shutdown

        thread = threading.Thread(target=producer, daemon=True, name='belka-generation')

        async def stream():
            thread.start()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    item = {'error': 'generation timeout', 'done': True}
                else:
                    try:
                        item = await asyncio.to_thread(chunks.get, True, min(.2, remaining))
                    except queue.Empty:
                        continue
                yield 'data: ' + json.dumps(item, ensure_ascii=False) + '\n\n'
                if item.get('done'):
                    break

        return GenerationResponse(stream(), thread, cancel, release)
    return app


app=create_app()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag,short,kind,default in [('num-gpus','n',int,1),('source','i',str,'sft'),('temperature','t',float,.8),
            ('top-k','k',int,50),('max-tokens','m',int,512),('model-tag','g',str,None),('step','s',int,None),('port','p',int,8000)]:
        parser.add_argument('-'+short,'--'+flag,type=kind,default=default)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--device-type',default='',choices=['','cpu','cuda','mps'])
    parser.add_argument('--min-p',type=float,default=0.0)
    parser.add_argument('--repetition-penalty',type=float,default=1.0)
    parser.add_argument('--repetition-window',type=int,default=64)
    args=parser.parse_args()
    settings=Settings(**vars(args),api_key=os.environ.get('BELKA_API_KEY',''))
    settings.validate()
    import uvicorn
    uvicorn.run(create_app(settings),host=settings.host,port=settings.port,limit_concurrency=64,timeout_keep_alive=5)


if __name__=='__main__': main()
