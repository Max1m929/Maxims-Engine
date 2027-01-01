#!/usr/bin/env python3
"""Maxims Engine authenticated loopback adapter, based on the Golden31 reference."""
import argparse
import base64
import codecs
import binascii
import hmac
import json
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import hashlib
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = ""
DIAG = True
MAX_OUTPUT = 131072
MAX_BODY = 32 * 1024 * 1024
STARTUP_SECONDS = 480

EOS, T_INST, T_INST_END, T_TOOL_CALLS, T_ARGS, T_CALL_ID, T_THINK, T_THINK_END = 2, 3, 4, 9, 32, 33, 34, 35
EFFORT = {"none": "low", "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max",
          "max": "max", "maximum": "max"}
EFFORT_DEFAULT = "high"
TEMP_DEFAULT = 0.0
TOP_P_DEFAULT = 0.95
KEEPALIVE_SECONDS = 15
QUEUE_SECONDS = 3600

TEMPLATE = "{#- Mirrors mistral_common (tokenizer v15) InstructTokenizerV15 + InstructRequestNormalizerV15 -#}\n{%- macro content(message, state, strip=false) -%}\n    {%- set state.sep = '\\n\\n' if state.text else '' -%}\n    {%- if message.content is string and message.content -%}\n        {%- set c = message.content -%}\n        {%- if message.role in ['user', 'tool'] and '<__media_' in c -%}\n            {#- upstream llama.cpp server: media markers inside a string, no separator before an image -#}\n            {%- if state.img_first and c.endswith('__>') -%}\n                {#- the moved image was emitted after [INST]; slicing keeps llama.cpp's media mark on the marker -#}\n                {%- set c = c[:(c.split('<__media_')[0] | length)] -%}\n            {%- endif -%}\n            {%- if c.startswith('<__media_') -%}\n                {%- set state.sep = '' -%}\n            {%- endif -%}\n            {%- if c -%}\n                {{- state.sep + c -}}\n                {%- set state.text = not c.endswith('__>') -%}\n            {%- endif -%}\n        {%- else -%}\n            {{- state.sep + (c.rstrip(' ') if strip else c) -}}\n            {%- set state.text = true -%}\n        {%- endif -%}\n    {%- elif message.content -%}\n        {%- set last = namespace(idx=-1) -%}\n        {%- if strip -%}\n            {%- for part in message.content if part.type == 'text' and part.text -%}\n                {%- set last.idx = loop.index0 -%}\n            {%- endfor -%}\n        {%- endif -%}\n        {%- set texts = namespace(idx=0) -%}\n        {%- for part in message.content -%}\n            {%- if part.type == 'text' -%}\n                {%- if part.text -%}\n                    {{- state.sep + (part.text.rstrip(' ') if texts.idx == last.idx else part.text) -}}\n                    {%- set texts.idx = texts.idx + 1 -%}\n                    {%- set state.sep = '' -%}\n                    {%- set state.text = true -%}\n                {%- endif -%}\n            {%- elif part.type in ['image', 'image_url', 'media_marker'] and message.role in ['user', 'tool'] -%}\n                {#- the user turn's single trailing image is moved to the front of the turn, like mistral_common -#}\n                {%- if not state.img_first -%}\n                    {{- part.text if part.type == 'media_marker' else '[IMG]' -}}\n                    {%- set state.sep = '' -%}\n                    {%- set state.text = false -%}\n                {%- endif -%}\n            {%- elif part.type == 'thinking' and message.role == 'assistant' -%}\n                {{- '[THINK]' + part.thinking -}}\n                {%- set state.sep = '' -%}\n                {%- set state.text = false -%}\n                {%- if part.closed is not defined or part.closed -%}\n                    {{- '[/THINK]' -}}\n                {%- endif -%}\n            {%- else -%}\n                {{- raise_exception('Unsupported content for ' + message.role) -}}\n            {%- endif -%}\n        {%- endfor -%}\n    {%- endif -%}\n{%- endmacro -%}\n\n{{- bos_token -}}\n{%- set ns = namespace(first_user=true, calls=[], results=[], text=false, img_first=false, strip_idx=-1) -%}\n{%- for message in messages -%}\n    {%- set idx = loop.index0 -%}\n    {%- set first = loop.first or messages[loop.index0 - 1].role != message.role -%}\n    {%- set last = loop.last or messages[loop.index].role != message.role -%}\n    {%- if first or message.role == 'system' -%}\n        {%- set ns.text = false -%}\n    {%- endif -%}\n    {%- if first and message.role in ['user', 'assistant'] -%}\n        {#- scan the run of consecutive messages with this role -#}\n        {%- set run = namespace(open=true, n_img=0, n_text=0, last_img=false, img='', think=false, strip_idx=-1) -%}\n        {%- for m in messages[idx:] -%}\n            {%- set mi = idx + loop.index0 -%}\n            {%- if m.role != message.role -%}\n                {%- set run.open = false -%}\n            {%- endif -%}\n            {%- if run.open -%}\n                {%- if m.reasoning_content or m.reasoning -%}\n                    {%- set run.think = true -%}\n                {%- endif -%}\n                {%- if m.content is string -%}\n                    {%- set pieces = m.content.split('<__media_') if m.role == 'user' else [m.content] -%}\n                    {%- if pieces[0] or (pieces | length > 1 and not m.content.endswith('__>')) -%}\n                        {%- set run.n_text = run.n_text + 1 -%}\n                        {%- set run.strip_idx = mi -%}\n                    {%- endif -%}\n                    {%- if pieces | length > 1 -%}\n                        {%- set run.n_img = run.n_img + pieces | length - 1 -%}\n                        {%- set run.img = m.content[(m.content | length) - (pieces[-1] | length) - 9:] -%}\n                        {%- set run.last_img = m.content.endswith('__>') -%}\n                    {%- elif m.content -%}\n                        {%- set run.last_img = false -%}\n                    {%- endif -%}\n                {%- elif m.content -%}\n                    {%- for part in m.content -%}\n                        {%- if part.type == 'text' and part.text -%}\n                            {%- set run.n_text = run.n_text + 1 -%}\n                            {%- set run.last_img = false -%}\n                            {%- set run.strip_idx = mi -%}\n                        {%- elif part.type in ['image', 'image_url', 'media_marker'] -%}\n                            {%- set run.n_img = run.n_img + 1 -%}\n                            {%- set run.last_img = true -%}\n                            {%- set run.img = part.text if part.type == 'media_marker' else '[IMG]' -%}\n                        {%- elif part.type == 'thinking' -%}\n                            {%- set run.think = true -%}\n                        {%- endif -%}\n                    {%- endfor -%}\n                {%- endif -%}\n            {%- endif -%}\n        {%- endfor -%}\n        {%- set ns.img_first = message.role == 'user' and run.n_img == 1 and run.last_img and run.n_text > 0 -%}\n        {%- set ns.img = run.img -%}\n        {#- a pure-text assistant turn has its trailing spaces stripped -#}\n        {%- set ns.strip_idx = run.strip_idx if message.role == 'assistant' and not run.think else -1 -%}\n    {%- endif -%}\n    {%- if message.role == 'system' -%}\n        {{- '[SYSTEM_PROMPT]' + content(message, ns) + '[/SYSTEM_PROMPT]' -}}\n    {%- elif message.role == 'user' -%}\n        {%- if ns.first_user -%}\n            {%- set ns.first_user = false -%}\n            {%- if tools -%}\n                {{- '[AVAILABLE_TOOLS][' -}}\n                {%- for tool in tools -%}\n                    {%- set fn = tool.function -%}\n                    {%- set spec = {'name': fn.name, 'description': fn.description or '', 'parameters': fn.parameters or {}} -%}\n                    {{- {'type': 'function', 'function': spec} | tojson -}}\n                    {%- if not loop.last %}{{ ', ' }}{% endif -%}\n                {%- endfor -%}\n                {{- '][/AVAILABLE_TOOLS]' -}}\n            {%- endif -%}\n            {%- set effort = reasoning_effort | default('high', true) -%}\n            {%- if effort not in ['low', 'high', 'max'] -%}\n                {{- raise_exception('reasoning_effort must be low, high or max') -}}\n            {%- endif -%}\n            {%- set settings = {'reasoning_effort': effort} -%}\n            {%- set schema = json_schema if json_schema is defined else none -%}\n            {%- if schema is none and response_format is defined and response_format is not none -%}\n                {%- if response_format.type == 'json_schema' -%}\n                    {%- set schema = (response_format.json_schema or {}).schema -%}\n                {%- elif response_format.type == 'json_object' -%}\n                    {%- set schema = {'anyOf': [{'type': 'object'}, {'type': 'array'}]} -%}\n                {%- endif -%}\n            {%- endif -%}\n            {%- if schema is not none -%}\n                {%- set settings = {'json_schema': schema, 'reasoning_effort': effort} -%}\n            {%- endif -%}\n            {{- '[MODEL_SETTINGS]' + (settings | tojson) + '[/MODEL_SETTINGS]' -}}\n        {%- endif -%}\n        {%- if first %}{{ '[INST]' + (ns.img if ns.img_first else '') }}{% endif -%}\n        {{- content(message, ns) -}}\n        {%- if last %}{{ '[/INST]' }}{% endif -%}\n    {%- elif message.role == 'assistant' -%}\n        {%- set reasoning = message.reasoning_content or message.reasoning -%}\n        {%- if reasoning -%}\n            {{- '[THINK]' + reasoning + '[/THINK]' -}}\n            {%- set ns.text = false -%}\n        {%- endif -%}\n        {{- content(message, ns, idx == ns.strip_idx) -}}\n        {%- if first %}{% set ns.calls = [] %}{% endif -%}\n        {%- set ns.calls = ns.calls + (message.tool_calls or []) -%}\n        {%- if last -%}\n            {%- for call in ns.calls -%}\n                {%- set args = call.function.arguments or {} -%}\n                {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' -}}\n                {{- args if args is string else args | tojson -}}\n            {%- endfor -%}\n            {%- if not message.prefix %}{{ eos_token }}{% endif -%}\n        {%- endif -%}\n    {%- elif message.role == 'tool' -%}\n        {%- set ns.results = ns.results + [message] -%}\n        {%- if last -%}\n            {%- set ids = ns.calls | map(attribute='id') | list -%}\n            {%- for id in ids if id -%}\n                {%- for result in ns.results if result.tool_call_id == id -%}\n                    {{- '[TOOL_RESULTS]' + content(result, namespace(text=false, img_first=false)) + '[/TOOL_RESULTS]' -}}\n                {%- endfor -%}\n            {%- endfor -%}\n            {%- for result in ns.results if not result.tool_call_id or result.tool_call_id not in ids -%}\n                {{- '[TOOL_RESULTS]' + content(result, namespace(text=false, img_first=false)) + '[/TOOL_RESULTS]' -}}\n            {%- endfor -%}\n            {%- set ns.results = [] -%}\n            {%- set ns.calls = [] -%}\n        {%- endif -%}\n    {%- else -%}\n        {{- raise_exception('Unsupported role: ' + message.role) -}}\n    {%- endif -%}\n{%- endfor -%}\n"
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n_ = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n_)
        n_ += 1
BYTEDEC = {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(i):
    t = TOKS[i]
    return t.encode() if i in CONTROL else bytes(BYTEDEC.get(ch, ord("?")) for ch in t)


# ------------------------------------------------------------------ the template
def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def _part_text(p):
    if not isinstance(p, dict):
        return {"type": "text", "text": str(p)}
    ty = p.get("type")
    if ty in ("text", "input_text", "output_text"):
        return {"type": "text", "text": p.get("text") or ""}
    if ty in ("image_url", "image", "input_image"):
        return {"type": "text", "text": "[image: this server was started without --mmproj]"}
    if ty == "thinking":
        return {"type": "thinking", "thinking": p.get("thinking") or ""}
    return {"type": "text", "text": p.get("text") or json.dumps(p, ensure_ascii=False)}


def clean_messages(messages):
    out = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        m = dict(m)
        role = m.get("role") or "user"
        if role == "developer":
            role = "system"
        m["role"] = role
        c = m.get("content")
        if isinstance(c, list):
            m["content"] = [_part_text(p) for p in c]
            if role != "assistant":   # thinking parts only in the assistant's messages
                m["content"] = [p if p["type"] == "text" else {"type": "text", "text": p.get("thinking", "")} for p in m["content"]]
        elif c is not None and not isinstance(c, str):
            m["content"] = json.dumps(c, ensure_ascii=False)
        if role == "assistant":
            calls = []
            for i, tc in enumerate(m.get("tool_calls") or []):
                fn = (tc or {}).get("function") or {}
                calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": fn.get("name") or "", "arguments": fn.get("arguments") or {}}})
            if calls:
                m["tool_calls"] = calls
        out.append(m)
    return out


def reasoning_budget_of(body, mx):
    """Optional RC4 thinking budget: int >= 0 and < max_tokens (the remainder is the answer reserve)."""
    v = body.get("reasoning_budget")
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError("invalid reasoning_budget")
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise ValueError("invalid reasoning_budget")
    if v < 0 or v >= mx:
        raise ValueError("reasoning_budget must be >= 0 and smaller than max_tokens")
    return v


def effort_of(body):
    v = body.get("reasoning_effort")
    if v is None:
        v = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
    if v is None and isinstance(body.get("reasoning"), dict):
        v = body["reasoning"].get("effort")
    return EFFORT.get(str(v).lower(), EFFORT_DEFAULT) if v is not None else EFFORT.get(EFFORT_DEFAULT, "high")


def render(messages, tools, effort, bos=""):
    tl = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type", "function") == "function":
            fn = t.get("function", t)
            tl.append({"type": "function", "function": {"name": fn.get("name"), "description": fn.get("description") or "",
                                                         "parameters": fn.get("parameters") or {}}})
    return TMPL.render(messages=clean_messages(messages), tools=tl or None, reasoning_effort=effort, bos_token=bos,
                       eos_token="</s>", add_generation_prompt=True)


# ------------------------------------------------------------------ the tokenizer (m5n_tok, kept up)
CHILD_LOCK = threading.RLock()
CHILDREN = []
CLOSING = False


def start_child(cmd, **kwargs):
    with CHILD_LOCK:
        if CLOSING:
            raise RuntimeError("server is stopping")
        CHILDREN[:] = [child for child in CHILDREN if child.poll() is None]
        child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, **kwargs)
        CHILDREN.append(child)
        return child


def stop_children():
    global CLOSING
    with CHILD_LOCK:
        CLOSING = True
        children = list(CHILDREN)
    for child in children:
        child.terminate()
    for child in children:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


class Tok:
    def __init__(self):
        self.lock = threading.Lock()
        self.p = None

    def ids(self, text, bos):
        b = text.encode("utf-8")
        with self.lock:
            if self.p is None or self.p.poll() is not None:
                self.p = start_child([A.tok, "--model", A.model], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
                ready = self.p.stdout.readline()
                if not ready.startswith(b"ready"):
                    self.p.terminate()
                    raise RuntimeError("m5n_tok did not start")
            self.p.stdin.write(f"{len(b)} {1 if bos else 0}\n".encode() + b)
            self.p.stdin.flush()
            ans = self.p.stdout.readline().split()
        if not ans or ans[0] != b"ok":
            raise RuntimeError("m5n_tok: " + b" ".join(ans[:8]).decode("utf-8", "replace"))
        return [int(x) for x in ans[1:]]


TOK = Tok()


# ------------------------------------------------------------------ pictures (--mmproj; 20 Dec): m5n_vis kept up, the engine's GENI
IMG_PAD = 10                      # [IMG]: the engine's image_pad; a picture is a run of them (the engine gives them their rows)
IMG_RE = re.compile("(\\d+)")   # a picture's place in the rendered prompt (private-use characters around its index)


def _img_source(p):
    v = p.get("image_url", p.get("image", p.get("url")))
    if isinstance(v, dict):
        v = v.get("url", v.get("data"))
    if not isinstance(v, str) or not v:
        raise ValueError("an image part without a url")
    head, sep, payload = v.partition(",")
    if not sep or not re.fullmatch(r"data:image/[A-Za-z0-9.+-]+;base64", head):
        raise ValueError("images require base64 image data URLs")
    try:
        data = base64.b64decode(payload, validate=True)
    except binascii.Error:
        raise ValueError("invalid base64 image") from None
    if not data:
        raise ValueError("empty image")
    return data


def take_images(messages):
    """The messages with each picture replaced by a text marker (its index), and the pictures' bytes in that order."""
    pics, out = [], []
    for m in messages or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image"):
                    if len(pics) >= 16:
                        raise ValueError("at most 16 images per request")
                    pics.append(_img_source(p))
                    parts.append({"type": "text", "text": f"{len(pics) - 1}"})
                else:
                    parts.append(p)
            m = dict(m, content=parts)
        out.append(m)
    return out, pics


class Vis:
    """Prepare pixels with vis27, then encode on the GPU and cache embeddings."""

    def __init__(self, workdir):
        self.p = None
        self.dir = workdir
        self.cache = {}   # sha -> (path, n, post ids); insertion order = age
        self.exe = A.vis

    def encode(self, data):
        sha = hashlib.sha256(data).hexdigest()
        if sha in self.cache:
            self.cache[sha] = self.cache.pop(sha)
            return sha, self.cache[sha]
        if self.p is None or self.p.poll() is not None:
            self.p = start_child(
                [self.exe, "--pixels", "--model", A.model, "--mmproj", A.mmproj,
                 "--threads", str(A.vis_threads), "--max-tokens", str(A.vis_max_tokens)],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            )
            if not self.p.stdout.readline().startswith(b"ready"):
                self.p.terminate()
                raise RuntimeError("vis27 did not start")
        pic = os.path.join(self.dir, sha + ".img")
        rows = os.path.join(self.dir, sha + ".sve")
        with open(pic, "wb") as f:
            f.write(data)
        try:
            self.p.stdin.write(f"{rows}\t{pic}\n".encode())
            self.p.stdin.flush()
            ans = self.p.stdout.readline().decode("utf-8", "replace").split()
        finally:
            os.unlink(pic)
        if len(ans) < 3 or ans[0] != "ok":
            raise RuntimeError("vis27 pixel preparation failed")
        ENGINE.send(f"VIS {rows}\t{rows}.gpu")
        reply = ENGINE.line(60)
        fields = reply.split() if reply else []
        if len(fields) < 2 or fields[0] != "VIS" or fields[1] != ans[1]:
            # A late/unexpected line cannot safely reach the next request.
            ENGINE.p.terminate()
            raise RuntimeError("GPU vision did not return the expected embedding rows")
        os.replace(rows + ".gpu", rows)
        ent = (rows, int(ans[1]), [int(x) for x in ans[3:]])
        print(f"m5n_server: a picture, {ent[1]} rows in {ans[2]} ms", file=sys.stderr, flush=True)
        self.cache[sha] = ent
        while len(self.cache) > 32:
            old = next(iter(self.cache))
            try:
                os.unlink(self.cache.pop(old)[0])
            except OSError:
                pass
        return sha, ent


VIS = None


def prompt_ids(text, pics):
    """The rendered prompt's token ids; with pictures also the embeddings file for GENI (their records in prompt order) and
    their keys (img_keys: a hash of each picture's bytes, so a later turn's prefix matches without its rows)."""
    if not pics:
        return TOK.ids(text, True), None, None
    pieces = IMG_RE.split(text)
    ids, files, keys = [], [], []
    for j, piece in enumerate(pieces):
        if j % 2 == 0:
            if piece or j == 0:
                ids += TOK.ids(piece, j == 0)
        else:
            index = int(piece)
            if index >= len(pics):
                raise ValueError("invalid image marker")
            sha, (rows, n, post) = VIS.encode(pics[index])
            ids += [IMG_PAD] * n + post
            files.append(rows)
            keys.append(sha[:16])
    emb = tempfile.NamedTemporaryFile(prefix="geni-", suffix=".sve", dir=VIS.dir, delete=False)
    try:
        with emb:
            for f in files:
                with open(f, "rb") as g:
                    emb.write(g.read())
    except BaseException:
        os.unlink(emb.name)
        raise
    return ids, emb.name, keys

# ------------------------------------------------------------------ the engine (q4e's line protocol)
STATE = {"ready": False, "busy": False, "n_total": 0, "n_cache": 0, "n_done": 0, "n_decoded": 0, "requests": 0, "t_start": 0.0,
         "info": ""}
TOTALS = {"prompt_tokens": 0, "prompt_seconds": 0.0, "cached_tokens": 0, "predicted": 0, "predicted_seconds": 0.0}
LOCK = threading.Lock()


class Engine:
    def __init__(self):
        cmd = [A.engine, "--serve", "--native", A.model, "--max-context", str(A.ctx),
               "--vision", "--lookup", str(getattr(A, "lookup", 3))]
        self.p = start_child(cmd)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            s = line.decode("utf-8", "replace").rstrip("\n")
            if s.startswith("INFO "):
                STATE["info"] = s[5:]
            elif s.startswith("READY"):
                STATE["ready"] = True
                print(f"m5n_server: the engine is ready ({s})", file=sys.stderr, flush=True)
            else:
                self.q.put(s)
        rc = self.p.wait()
        print(f"m5n_server: the engine ended (exit {rc}); the server ends too", file=sys.stderr, flush=True)
        STATE["ready"] = False
        self.q.put("ERR engine exited")

    def send(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def line(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None


ENGINE = None


def gen_line(ids, mx, body, emb=None, keys=None):
    kv = [f"img_keys={','.join(keys)}"] if emb else []

    def num(key, name, conv=float):
        v = body.get(key)
        if v is not None:
            try:
                kv.append(f"{name}={conv(v)}")
            except (TypeError, ValueError):
                pass

    if body.get("temperature") is None:
        kv.append(f"temperature={TEMP_DEFAULT}")
        if body.get("top_p") is None:
            kv.append(f"top_p={TOP_P_DEFAULT}")
    num("temperature", "temperature")
    num("top_p", "top_p")
    num("top_k", "top_k", int)
    num("min_p", "min_p")
    num("repeat_penalty", "penalty_repeat")
    num("frequency_penalty", "penalty_freq")
    num("presence_penalty", "penalty_present")
    num("repeat_last_n", "penalty_last_n", int)
    num("seed", "seed", int)
    if emb:
        return f"GENI {mx} {' '.join(kv)} {emb} {','.join(map(str, ids))}".replace("  ", " ")
    return f"GEN {mx} {' '.join(kv)} {','.join(map(str, ids))}".replace("  ", " ")


# ------------------------------------------------------------------ the reply: reasoning, content, tool calls
from collections import deque
class ReasoningGuard:
    """Only call with reasoning text chunks. No content logging."""
    def __init__(self):
        self.tail=deque(maxlen=4096)
        self.n=0
        self.hits=0
    def feed(self,text):
        for ch in text:
            self.tail.append(ch)
            self.n+=1
            if len(self.tail)==4096 and self.n%512==0:
                s=''.join(self.tail)
                windows={s[i:i+80] for i in range(len(s)-79)}
                self.hits=self.hits+1 if len(windows)<=600 else 0
                if self.hits>=3:return True
        return False
class Parts:
    def __init__(self, diag=True):
        self.diag = diag
        self.mode = "c"          # c content, r reasoning, name / id / args inside a [TOOL_CALLS]
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.name, self.args = [], []
        self.calls = 0
        self.content_started = False
        # RC4 exact token accounting. Categories are mutually exclusive and sum to generated tokens.
        self.telemetry = {"reasoning": 0, "answer": 0, "tool": 0, "control": 0}
        self.reasoning_tokens = 0   # generated reasoning *text* tokens (T_THINK marker excluded)

    def _count(self, tok):
        if not self.diag:
            return
        if tok == T_THINK:
            self.telemetry["reasoning"] += 1
        elif tok in (T_THINK_END, EOS):
            self.telemetry["control"] += 1
        elif tok in (T_TOOL_CALLS, T_ARGS, T_CALL_ID):
            self.telemetry["tool"] += 1
        elif self.mode == "r":
            self.telemetry["reasoning"] += 1
            self.reasoning_tokens += 1
        elif self.mode in ("name", "id", "args"):
            self.telemetry["tool"] += 1
        else:
            self.telemetry["answer"] += 1

    def force_think_end(self):
        """Close reasoning without counting a generated token: the continuation injects [/THINK]."""
        out = []
        self._flush(out)
        self.mode = "c"
        return out

    def _flush(self, out):
        t = self.dec.decode(b"", final=True)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        if t:
            self._text(t, out)

    def _text(self, t, out):
        if self.mode == "r":
            out.append(("r", t))
        elif self.mode == "c":
            if not self.content_started:   # the answer's first characters after [/THINK]: no leading blank lines
                t = t.lstrip("\n")
                if not t:
                    return
                self.content_started = True
            out.append(("c", t))
        elif self.mode == "name":
            self.name.append(t)
        elif self.mode == "args":
            self.args.append(t)

    def _end_call(self, out):
        if self.mode in ("name", "args", "id"):
            name = "".join(self.name).strip()
            raw = "".join(self.args).strip()
            try:
                args = json.dumps(json.loads(raw), ensure_ascii=False) if raw else "{}"
            except ValueError:
                args = raw
            if name:
                out.append(("tool", {"name": name, "arguments": args}))
                self.calls += 1
            self.name, self.args = [], []
            self.mode = "c"

    def feed(self, tok):
        out = []
        self._count(tok)
        if tok in CONTROL:
            self._flush(out)
            if tok == T_THINK:
                self._end_call(out)
                self.mode = "r"
            elif tok == T_THINK_END:
                self.mode = "c"
            elif tok == T_TOOL_CALLS:
                self._end_call(out)
                self.mode = "name"
            elif tok == T_CALL_ID:
                if self.mode == "name":
                    self.mode = "id"
            elif tok == T_ARGS:
                if self.mode in ("name", "id"):
                    self.mode = "args"
            elif tok == EOS:
                self._end_call(out)
            return out
        t = self.dec.decode(token_bytes(tok))
        if t:
            self._text(t, out)
        return out

    def finish(self):
        out = []
        self._flush(out)
        self._end_call(out)
        return out


# ------------------------------------------------------------------ HTTP
class ClientDisconnected(Exception):
    pass


class ChatStream:
    def __init__(self, handler, cid, created):
        self.h = handler
        self.chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": A.alias}
        self.last = time.monotonic()
        self.calls = 0

    def start(self):
        h = self.h
        h.close_connection = True
        h.connection.settimeout(10)
        try:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.event({"role": "assistant", "content": None})

    def write(self, data):
        try:
            self.h.wfile.write(data)
            self.h.wfile.flush()
        except OSError as ex:
            raise ClientDisconnected from ex
        self.last = time.monotonic()

    def data(self, obj):
        self.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")

    def event(self, delta, finish=None, **extra):
        self.data({**self.chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def keepalive(self):
        if time.monotonic() - self.last >= KEEPALIVE_SECONDS:
            self.write(b": keepalive\n\n")

    def part(self, kind, val):
        if kind in ("r", "c"):
            self.event({"reasoning_content" if kind == "r" else "content": val})
            return
        self.event({"tool_calls": [{"index": self.calls, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                    "function": {"name": val["name"], "arguments": val["arguments"]}}]})
        self.calls += 1


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        b = obj.encode() if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        try:
            self.end_headers()
            self.wfile.write(b)
        except OSError:
            self.close_connection = True

    def setup(self):
        self.request.settimeout(30)
        super().setup()

    def _authorized(self):
        values = self.headers.get_all("Authorization", [])
        if KEY and len(values) == 1 and hmac.compare_digest(values[0].encode(), ("Bearer " + KEY).encode()):
            return True
        self.close_connection = True
        self._send(401, {"error": "unauthorized"})
        return False

    def _body(self):
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get("Transfer-Encoding") is not None:
            raise ValueError("Content-Length required")
        size = int(lengths[0])
        if size > MAX_BODY:
            raise OverflowError("body exceeds 32 MiB")
        if size < 1:
            raise ValueError("empty body")
        raw = self.rfile.read(size)
        body = json.loads(raw)
        if len(raw) != size or not isinstance(body, dict):
            raise ValueError("expected a complete JSON object")
        return body

    def _gone(self, streaming):
        poller = select.poll()
        poller.register(self.connection, 0 if streaming else select.POLLIN)
        for _, events in poller.poll(0):
            if events & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                return True
            if events & select.POLLIN:
                try:
                    return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
                except BlockingIOError:
                    return False
                except OSError:
                    return True
        return False

    def do_GET(self):
        if not self._authorized():
            return
        path = self.path.split("?", 1)[0]
        if path not in ("/health", "/props", "/v1/models"):
            self.close_connection=True
            return self._send(404,{"error":"not found"})
        if path == "/health":
            if not STATE["ready"]:
                return self._send(503, {"status": "loading", "loaded": False, "error": {"message": "Loading model", "code": 503}})
            return self._send(200, {"status": "ok"})
        if path == "/props":
            return self._send(200, {"default_generation_settings": {"n_ctx": A.ctx, "params": {"temperature": TEMP_DEFAULT}},
                                    "total_slots": 1, "model_alias": A.alias, "default_effort": EFFORT_DEFAULT, "hyperloop_mode": "off", "chat_template": TEMPLATE,
                                    "build_info": "Maxims Engine V5.5 Experimental" if "THINK_ON" in os.environ else "Maxims Engine legacy",
                                    "lora": "concise-think-1.0" if os.environ.get("THINK_ON") == "1" else "off",
                                    "workflow_budget": None, "lookup": getattr(A, "lookup", 3), "modalities": {"vision": bool(A.mmproj), "audio": False}})
        if path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": A.alias, "object": "model", "owned_by": "m5n",
                                                                "meta": {"n_ctx_train": 1048576, "n_ctx": A.ctx}}]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self.close_connection = True
            return self._send(404, {"error": "not found"})
        try:
            body = self._body()
        except OverflowError:
            self.close_connection = True
            return self._send(413, {"error": "body exceeds 32 MiB"})
        except (ValueError, OSError):
            self.close_connection = True
            return self._send(400, {"error": "invalid JSON request body"})
        return self.chat(body)

    def chat(self, body):
        t0 = time.time()
        if not STATE["ready"]:
            return self._send(503, {"error": {"message": "Loading model", "code": 503}})
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(t0)
        stream = ChatStream(self, cid, created) if body.get("stream") else None

        def service():
            if self._gone(stream is not None):
                raise ClientDisconnected
            if stream:
                stream.keepalive()

        acquired = False
        in_flight = False
        emb = None
        done = None
        try:
            if stream:
                stream.start()
            service()
            acquired = LOCK.acquire(blocking=False)
            limit = time.monotonic() + QUEUE_SECONDS
            while not acquired:
                if time.monotonic() > limit:
                    raise TimeoutError("timed out waiting for the engine")
                service()
                acquired = LOCK.acquire(timeout=1)
            t_prepare = time.time()
            tools = body.get("tools") if body.get("tool_choice") != "none" else None
            msgs, pics = take_images(body.get("messages") or [])
            ids, emb, keys = prompt_ids(render(msgs, tools, effort_of(body)), pics)
            t_tok = time.time() - t_prepare
            room = A.ctx - len(ids) - 9
            if room < 1:
                raise ValueError(f"prompt of {len(ids)} tokens exceeds context of {A.ctx}")
            requested = body.get("max_tokens") or body.get("max_completion_tokens")
            mx = min(int(requested) if requested is not None else MAX_OUTPUT, room, MAX_OUTPUT)
            if mx < 1:
                raise ValueError("max_tokens must be positive")
            budget = reasoning_budget_of(body, mx)
            if budget is not None and pics:
                raise ValueError("reasoning_budget is not supported with images")
            STATE.update(busy=True, n_total=len(ids), n_cache=0, n_done=0, n_decoded=0, t_start=time.time())
            STATE["requests"] += 1
            pp = Parts(DIAG)
            think, content, calls = [], [], []
            out = []
            stopped = False
            phases = []
            phase_ids = ids
            # Bound the first phase so an in-flight draft window cannot consume the answer reserve.
            phase_max = min(mx, 1 if budget == 0 else budget + 2) if budget is not None else mx
            phase_i = 0
            generated_total = 0
            prompt_ms_total = 0.0
            decode_ms_total = 0.0
            first_reused = None
            cache_first = []
            forced_think_end = 0
            budget_used = False
            loop_guard = ReasoningGuard()
            loop_detected = False
            t_engine = time.monotonic()
            t_first_token = t_first_reasoning = t_first_visible = t_reasoning_end = None
            final_fin = "stop"

            def cache_line(p):
                d = {"restored": int(p[1])}
                if len(p) >= 7:
                    try:
                        d.update(matched=int(p[2]), snapshot_pos=int(p[3]), snapshots_left=int(p[4]),
                                 held=int(p[5]), fallback=p[6] == "1")
                    except ValueError:
                        pass
                return d

            while True:
                in_flight = True
                ENGINE.send(gen_line(phase_ids, phase_max, body, emb, keys))
                done = None
                stop_for_budget = False
                while done is None:
                    line = ENGINE.line(1.0)
                    if line is None:
                        try:
                            service()
                        except ClientDisconnected:
                            if not stopped:
                                ENGINE.send("STOP")
                                stopped = True
                            if not stream:
                                raise
                        continue
                    if line.startswith("T "):
                        tok = int(line[2:])
                        now = time.monotonic()
                        if t_first_token is None:
                            t_first_token = now
                        mode_before = pp.mode
                        out.append(tok)
                        STATE["n_decoded"] = generated_total + len(out) - forced_think_end
                        if t_first_reasoning is None and (tok == T_THINK or (mode_before == "r" and tok not in CONTROL)):
                            t_first_reasoning = now
                        if tok == T_THINK_END:
                            t_reasoning_end = now
                        for kind, val in pp.feed(tok):
                            if kind == "r" and not budget_used and not loop_detected:
                                loop_detected = loop_guard.feed(val)
                            if t_first_visible is None and kind in ("c", "tool"):
                                t_first_visible = now
                            if stream and not stopped:
                                try:
                                    stream.part(kind, val)
                                except ClientDisconnected:
                                    ENGINE.send("STOP")
                                    stopped = True
                            if kind == "tool":
                                calls.append(val)
                            else:
                                (think if kind == "r" else content).append(val)
                        if not budget_used and pp.mode == "r" and (loop_detected or (budget is not None and pp.reasoning_tokens >= budget)):
                            budget_used = True
                            if not stopped:
                                ENGINE.send("STOP")
                                stop_for_budget = True
                    elif line.startswith("RESUME "):
                        p = line.split()
                        STATE["n_cache"] = int(p[1])
                        if first_reused is None:
                            first_reused = int(p[1])
                        cache_first.append(cache_line(p))
                    elif line.startswith("PP "):
                        p = line.split()
                        STATE["n_done"] = int(p[1]) - STATE["n_cache"]
                        if stream and not stopped:
                            try:
                                stream.keepalive()
                            except ClientDisconnected:
                                ENGINE.send("STOP")
                                stopped = True
                        elif not stopped and self._gone(False):
                            ENGINE.send("STOP")
                            stopped = True
                    elif line.startswith("DONE "):
                        done = line.split()
                        in_flight = False
                    elif line.startswith("ERR "):
                        in_flight = False
                        raise RuntimeError("engine: " + line[4:])
                d = done
                n_p, pms, dms, fin_p, reused_p = int(d[1]), float(d[3]), float(d[4]), d[5], int(d[8])
                generated_total += n_p
                prompt_ms_total += pms
                decode_ms_total += dms
                phases.append({"n": n_p, "prompt_n": len(phase_ids) - reused_p, "cache_n": reused_p,
                               "prompt_ms": pms, "decode_ms": dms, "finish": fin_p})
                final_fin = fin_p
                if first_reused is None:
                    first_reused = reused_p
                if (stop_for_budget or (budget is not None and phase_i == 0 and ((pp.mode == "r" and generated_total >= budget) or (fin_p == "length" and generated_total == phase_max)))) and phase_i == 0 and generated_total < mx and not stopped:
                    if pp.mode == "r":
                        for kind, val in pp.force_think_end():
                            if stream and not stopped:
                                try:
                                    stream.part(kind, val)
                                except ClientDisconnected:
                                    ENGINE.send("STOP")
                                    stopped = True
                            if kind == "tool":
                                calls.append(val)
                            else:
                                (think if kind == "r" else content).append(val)
                        out.append(T_THINK_END)
                        forced_think_end += 1
                        t_reasoning_end = time.monotonic()
                    phase_ids = list(ids) + out
                    phase_max = min(mx - generated_total, A.ctx - len(phase_ids) - 9)
                    if phase_max <= 0:
                        final_fin = "length"
                        break
                    phase_i += 1
                    continue
                break
            for kind, val in pp.finish():
                if stream and not stopped:
                    stream.part(kind, val)
                if kind == "tool":
                    calls.append(val)
                else:
                    (think if kind == "r" else content).append(val)
            if stopped:
                raise ClientDisconnected
            # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <acc> <off> <reused>
            n, prompt_ms, decode_ms, fin = generated_total, prompt_ms_total, decode_ms_total, final_fin
            reused = first_reused or 0
            finish = "tool_calls" if calls else ("stop" if fin == "stop" else "length" if fin == "length" else "stop")
            read = len(ids) - reused

            def elapsed(x):
                return round((x - t_engine) * 1000.0, 3) if x is not None else None

            counts = dict(pp.telemetry)
            timings = {"prompt_n": read, "cache_n": reused, "prompt_ms": prompt_ms, "prompt_per_second": read / max(prompt_ms / 1000, 1e-9),
                       "predicted_n": n, "predicted_ms": decode_ms, "predicted_per_second": n / max(decode_ms / 1000, 1e-9),
                       "draft_n": 0, "draft_n_accepted": 0}
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n,
                     "prompt_tokens_details": {"cached_tokens": reused}}
            if DIAG:
                timings.update({"phases": phases, "tokens": counts,
                                "token_ms": {"first_token": elapsed(t_first_token), "first_reasoning": elapsed(t_first_reasoning),
                                             "first_visible": elapsed(t_first_visible), "reasoning_end": elapsed(t_reasoning_end)},
                                "reasoning_budget": budget, "forced_think_end": forced_think_end, "cache": cache_first})
                usage["completion_tokens_details"] = counts
            TOTALS["prompt_tokens"] += read
            TOTALS["prompt_seconds"] += prompt_ms / 1000
            TOTALS["cached_tokens"] += reused
            TOTALS["predicted"] += n
            TOTALS["predicted_seconds"] += decode_ms / 1000
            print(f"m5n_server: request: prompt {len(ids)} tokens ({reused} reused, {read} read in {prompt_ms / 1000:.1f} s), "
                  f"tokenize {1000 * t_tok:.0f} ms, {n} written in {decode_ms / 1000:.1f} s ({timings['predicted_per_second']:.1f} tok/s), "
                  f"{len(calls)} tool calls, {fin}", file=sys.stderr, flush=True)
            if stream:
                stream.event({}, finish, usage=usage, timings=timings)
                stream.write(b"data: [DONE]\n\n")
                return
            message = {"role": "assistant", "content": "".join(content).strip() or (None if calls else ""),
                       "reasoning_content": "".join(think).strip()}
            if calls:
                message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": c} for c in calls]
            return self._send(200, {"id": cid, "object": "chat.completion", "created": created, "model": A.alias,
                                    "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                                    "usage": usage, "timings": timings, "cap_phases": [p["n"] for p in phases], "token_sha": hashlib.sha256(json.dumps(out).encode()).hexdigest()})
        except ClientDisconnected:
            self.close_connection = True
            print("m5n_server: the client left", file=sys.stderr, flush=True)
            if in_flight:   # Drain the stopped generation before releasing the protocol lock.
                t_end = time.monotonic() + 600
                while time.monotonic() < t_end:
                    line = ENGINE.line(1.0)
                    if line and (line.startswith("DONE ") or line.startswith("ERR ")):
                        break
                else:
                    ENGINE.p.terminate()
        except (ValueError, TypeError, jinja2.exceptions.TemplateError) as ex:
            if in_flight:
                ENGINE.p.terminate()
            if stream:
                self.close_connection = True
                try:
                    stream.data({"error": {"message": str(ex)}})
                except ClientDisconnected:
                    pass
                return
            return self._send(400, {"error": {"message": str(ex)}})
        except Exception as ex:
            if in_flight:
                ENGINE.p.terminate()
            print(f"m5n_server: failed: {ex}", file=sys.stderr, flush=True)
            if stream:
                try:
                    self.close_connection = True
                    stream.data({"error": {"message": "worker request failed"}})
                except ClientDisconnected:
                    pass
                return
            return self._send(500, {"error": {"message": "worker request failed"}})
        finally:
            if acquired:
                STATE.update(busy=False)
                LOCK.release()
            if emb:
                try:
                    os.unlink(emb)
                except OSError:
                    pass


def _stop(*_):
    raise SystemExit(0)


def serve():
    global ENGINE, VIS
    # GENI carries a path in a space-delimited native command.
    with tempfile.TemporaryDirectory(prefix="golden-v2-", dir="/tmp") as workdir:
        with ThreadingHTTPServer(("127.0.0.1", A.port), H) as srv:
            srv.timeout = 0.5
            try:
                VIS = Vis(workdir)
                ENGINE = Engine()
                deadline = time.monotonic() + STARTUP_SECONDS
                print(f"Maxims Engine: {A.alias} on 127.0.0.1:{A.port}, context {A.ctx}", file=sys.stderr, flush=True)
                while ENGINE.p.poll() is None:
                    if not STATE["ready"] and time.monotonic() >= deadline:
                        print("Maxims Engine: engine readiness timed out", file=sys.stderr)
                        break
                    srv.handle_request()
                return 1
            finally:
                stop_children()


def main():
    global A, KEY, TOKS, CONTROL, TMPL, jinja2
    ap = argparse.ArgumentParser(description="Maxims Engine adapter (start with launcher.py)")
    for name in ("model", "engine", "tok", "mmproj", "vis"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--lookup", type=int, choices=(0, 3), default=3)
    ap.add_argument("--alias", default="scream-iq")
    ap.add_argument("--port", type=int, required=True)
    A = ap.parse_args()
    A.ctx, A.vis_threads, A.vis_max_tokens = 196608, 4, 512
    KEY = os.environ.pop("GOLDEN_API_KEY", "")
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]{24,}={0,2}", KEY):
        ap.error("set GOLDEN_API_KEY to a strong bearer token (at least 24 characters)")
    if sys.platform != "linux" or not 1 <= A.port <= 65535:
        ap.error("requires Linux and a valid port")
    import gguf
    import jinja2.sandbox

    r = gguf.GGUFReader(A.model)
    f = r.fields["tokenizer.ggml.tokens"]
    TOKS = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
    tt = r.fields["tokenizer.ggml.token_type"]
    CONTROL = {i for i, index in enumerate(tt.data) if int(tt.parts[index][0]) == 3}
    del r, f, tt
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    TMPL = env.from_string(TEMPLATE)
    os.umask(0o077)
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    return serve()


if __name__ == "__main__":
    sys.exit(main())

