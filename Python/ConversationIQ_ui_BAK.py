#!/usr/bin/env python3
"""
Live audio transcription UI - Deepgram + ChatGPT
Captures speaker output via WASAPI/Stereo Mix, transcribes live,
sends to ChatGPT on demand.
"""

import asyncio
import json
import queue
import sys
import signal
import subprocess
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk
import urllib.request
import urllib.error

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

try:
    import sounddevice as sd
except ImportError:
    print("Installing sounddevice..."); install("sounddevice")
    import sounddevice as sd

try:
    import websockets
except ImportError:
    print("Installing websockets..."); install("websockets")
    import websockets

try:
    import numpy as np
except ImportError:
    print("Installing numpy..."); install("numpy")
    import numpy as np

TARGET_RATE = 16000
CHANNELS = 1
CHUNK_MS = 250
NATIVE_RATE = None
audio_queue = queue.Queue()
running = False
ws_conn = None
stream = None
loop = None
loop_thread = None

def find_stereo_mix():
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    wasapi_idx = None
    for i, api in enumerate(hostapis):
        if 'wasapi' in api['name'].lower():
            wasapi_idx = i
            break
    results = []
    for i, d in enumerate(devices):
        if d['max_input_channels'] > 0:
            name = d['name'].lower()
            is_wasapi = (d['hostapi'] == wasapi_idx) if wasapi_idx is not None else True
            if is_wasapi:
                results.append((i, d['name']))
    return results

def audio_callback(indata, frames, time, status):
    if not running:
        return
    if NATIVE_RATE and NATIVE_RATE != TARGET_RATE:
        ratio = TARGET_RATE / NATIVE_RATE
        out_len = max(1, int(len(indata) * ratio))
        resampled = np.zeros((out_len, indata.shape[1]), dtype=np.float32)
        for ch in range(indata.shape[1]):
            resampled[:, ch] = np.interp(
                np.linspace(0, len(indata)-1, out_len),
                np.arange(len(indata)),
                indata[:, ch]
            )
        audio_queue.put(resampled)
    else:
        audio_queue.put(indata.copy())

async def deepgram_stream(dg_key, on_transcript, on_status):
    global ws_conn, running
    url = (
        "wss://api.deepgram.com/v1/listen"
        "?model=nova-2&language=en&punctuate=true"
        "&interim_results=true&smart_format=true"
        f"&encoding=linear16&sample_rate={TARGET_RATE}"
        f"&channels={CHANNELS}&endpointing=800"
    )
    try:
        async with websockets.connect(
            url,
            additional_headers={"Authorization": f"Token {dg_key}"}
        ) as ws:
            ws_conn = ws
            on_status("Connected. Listening...")

            async def sender():
                while running:
                    try:
                        chunk = await asyncio.get_event_loop().run_in_executor(
                            None, lambda: audio_queue.get(timeout=0.5)
                        )
                        pcm = (chunk * 32767).astype(np.int16)
                        await ws.send(pcm.tobytes())
                    except queue.Empty:
                        continue
                    except Exception:
                        break

            async def receiver():
                async for message in ws:
                    try:
                        msg = json.loads(message)
                        if msg.get('type') == 'Results':
                            alt = msg.get('channel', {}).get('alternatives', [{}])[0]
                            text = alt.get('transcript', '')
                            is_final = msg.get('is_final', False)
                            if text:
                                on_transcript(text, is_final)
                    except Exception:
                        pass

            await asyncio.gather(sender(), receiver())
    except Exception as e:
        on_status(f"Error: {e}")

def send_to_chatgpt(oai_key, system_prompt, model, transcript, on_response):
    if not oai_key.strip():
        on_response("No OpenAI API key provided.")
        return
    if not transcript.strip():
        on_response("No transcript to send.")
        return

    payload = json.dumps({
        "model": model,
        "stream": True,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f'Audio transcript: "{transcript}"'}
        ]
    }).encode()

    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {oai_key}"
        }
    )
    try:
        with urllib.request.urlopen(req) as resp:
            out = ""
            for line in resp:
                line = line.decode().strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content", "")
                    if delta:
                        out += delta
                        on_response(out, partial=True)
                except Exception:
                    pass
            on_response(out, partial=False)
    except Exception as e:
        on_response(f"ChatGPT error: {e}", partial=False)


def send_to_chatgpt_history(oai_key, model, messages, on_partial, on_done):
    if not oai_key.strip():
        on_partial("No OpenAI API key provided.")
        on_done("No OpenAI API key provided.")
        return

    payload = json.dumps({
        "model": model,
        "stream": True,
        "messages": messages
    }).encode()

    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {oai_key}"
        }
    )
    try:
        with urllib.request.urlopen(req) as resp:
            out = ""
            for line in resp:
                line = line.decode().strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content", "")
                    if delta:
                        out += delta
                        on_partial(out)
                except Exception:
                    pass
            on_done(out)
    except Exception as e:
        msg = f"ChatGPT error: {e}"
        on_partial(msg)
        on_done(msg)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Live Transcription")
        self.root.geometry("900x700")
        self.transcript_text = ""
        self.conversation_history = []
        self.build_ui()
        self.devices = find_stereo_mix()
        for idx, name in self.devices:
            self.device_var.set(name)
            self.device_combo['values'] = [n for _, n in self.devices]
            break

    def build_ui(self):
        pad = {"padx": 8, "pady": 4}

        # Keys frame
        keys_frame = tk.LabelFrame(self.root, text="API Keys", padx=8, pady=6)
        keys_frame.pack(fill=tk.X, padx=10, pady=(10,0))

        tk.Label(keys_frame, text="Deepgram key:").grid(row=0, column=0, sticky='w')
        self.dg_key = tk.Entry(keys_frame, width=50, show="*")
        self.dg_key.grid(row=0, column=1, padx=6, pady=2, sticky='w')

        tk.Label(keys_frame, text="OpenAI key:").grid(row=1, column=0, sticky='w')
        self.oai_key = tk.Entry(keys_frame, width=50, show="*")
        self.oai_key.grid(row=1, column=1, padx=6, pady=2, sticky='w')

        # Device + model
        opts_frame = tk.LabelFrame(self.root, text="Settings", padx=8, pady=6)
        opts_frame.pack(fill=tk.X, padx=10, pady=(6,0))

        tk.Label(opts_frame, text="Audio device:").grid(row=0, column=0, sticky='w')
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(opts_frame, textvariable=self.device_var, width=45)
        self.device_combo.grid(row=0, column=1, padx=6, pady=2, sticky='w')

        tk.Label(opts_frame, text="ChatGPT model:").grid(row=1, column=0, sticky='w')
        self.model_var = tk.StringVar(value="gpt-4o")
        ttk.Combobox(opts_frame, textvariable=self.model_var,
                     values=["gpt-4o", "gpt-4o-mini"], width=20).grid(row=1, column=1, padx=6, pady=2, sticky='w')

        tk.Label(opts_frame, text="Constraints:").grid(row=2, column=0, sticky='nw')
        self.system_prompt = tk.Text(opts_frame, width=50, height=4)
        self.system_prompt.insert("1.0", "You are listening to a live conversation. Answer questions about what you hear. Be concise.")
        self.system_prompt.grid(row=2, column=1, padx=6, pady=2, sticky='w')

        # Controls
        ctrl_frame = tk.Frame(self.root)
        ctrl_frame.pack(fill=tk.X, padx=10, pady=6)

        self.start_btn = tk.Button(ctrl_frame, text="Start Listening", bg="#2563eb", fg="white",
                                   font=("", 11, "bold"), padx=16, pady=6, command=self.start)
        self.start_btn.pack(side=tk.LEFT, padx=(0,8))

        self.stop_btn = tk.Button(ctrl_frame, text="Stop", bg="#e5e7eb", fg="#333",
                                  font=("", 11), padx=16, pady=6, command=self.stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0,8))

        self.send_btn = tk.Button(ctrl_frame, text="Send to ChatGPT", bg="#16a34a", fg="white",
                                  font=("", 11), padx=16, pady=6, command=self.send_to_gpt)
        self.send_btn.pack(side=tk.LEFT, padx=(0,8))

        self.clear_btn = tk.Button(ctrl_frame, text="Clear", bg="#e5e7eb", fg="#333",
                                   font=("", 11), padx=16, pady=6, command=self.clear)
        self.clear_btn.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Not running")
        tk.Label(ctrl_frame, textvariable=self.status_var, fg="#666").pack(side=tk.LEFT, padx=16)

        # Panels
        panels = tk.Frame(self.root)
        panels.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0,10))

        left = tk.LabelFrame(panels, text="Live Transcript")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0,5))
        self.transcript_box = scrolledtext.ScrolledText(left, wrap=tk.WORD, font=("", 11))
        self.transcript_box.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        right = tk.LabelFrame(panels, text="ChatGPT Response")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5,0))
        self.response_box = scrolledtext.ScrolledText(right, wrap=tk.WORD, font=("", 11))
        self.response_box.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def get_device_idx(self):
        selected = self.device_var.get()
        for idx, name in self.devices:
            if name == selected:
                return idx
        return None

    def start(self):
        global running, loop, loop_thread, NATIVE_RATE, stream

        dg_key = self.dg_key.get().strip()
        if not dg_key:
            self.set_status("Enter Deepgram API key")
            return

        device_idx = self.get_device_idx()
        if device_idx is None:
            self.set_status("No audio device selected")
            return

        device_info = sd.query_devices(device_idx)
        NATIVE_RATE = int(device_info['default_samplerate'])
        CHUNK_FRAMES = int(NATIVE_RATE * CHUNK_MS / 1000)

        running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.set_status(f"Connecting... ({device_info['name']} @ {NATIVE_RATE}Hz)")

        # Clear audio queue
        while not audio_queue.empty():
            try: audio_queue.get_nowait()
            except: pass

        # Start audio stream
        stream = sd.InputStream(
            device=device_idx,
            channels=CHANNELS,
            samplerate=NATIVE_RATE,
            dtype='float32',
            blocksize=CHUNK_FRAMES,
            callback=audio_callback
        )
        stream.start()

        # Start asyncio loop in background thread
        loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(
            target=lambda: loop.run_until_complete(
                deepgram_stream(dg_key, self.on_transcript, self.set_status)
            ),
            daemon=True
        )
        loop_thread.start()

    def stop(self):
        global running, stream
        running = False
        if stream:
            try: stream.stop(); stream.close()
            except: pass
            stream = None
        if loop:
            loop.call_soon_threadsafe(loop.stop)
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.set_status("Stopped")

    def on_transcript(self, text, is_final):
        def update():
            if is_final:
                self.transcript_box.insert(tk.END, text + "\n")
                self.transcript_box.see(tk.END)
                self.transcript_text += text + " "
            else:
                # Show partial in place - just append with indicator
                pass
        self.root.after(0, update)

    def send_to_gpt(self):
        text = self.transcript_text.strip()
        if not text:
            self.set_status("No transcript yet")
            return
        self.response_box.delete("1.0", tk.END)
        self.response_box.insert(tk.END, "Thinking...\n")
        oai_key = self.oai_key.get().strip()
        constraints = self.system_prompt.get("1.0", tk.END).strip()
        model = self.model_var.get()

        # Add current transcript to history as user message
        self.conversation_history.append({"role": "user", "content": text})
        self.transcript_text = ""

        # Build messages: constraints as system + full history
        messages = [{"role": "system", "content": constraints}] + self.conversation_history

        history_snapshot = list(self.conversation_history)

        def run():
            send_to_chatgpt_history(oai_key, model, messages,
                lambda out, partial=False: self.root.after(0, lambda: self.update_response(out)),
                lambda final_out: self.root.after(0, lambda: self.on_gpt_done(final_out)))
        threading.Thread(target=run, daemon=True).start()

    def on_gpt_done(self, response_text):
        self.conversation_history.append({"role": "assistant", "content": response_text})

    def update_response(self, text):
        self.response_box.delete("1.0", tk.END)
        self.response_box.insert(tk.END, text)
        self.response_box.see(tk.END)

    def clear(self):
        self.transcript_text = ""
        self.conversation_history = []
        self.transcript_box.delete("1.0", tk.END)
        self.response_box.delete("1.0", tk.END)

    def set_status(self, msg):
        self.root.after(0, lambda: self.status_var.set(msg))

if __name__ == '__main__':
    root = tk.Tk()
    app = App(root)
    root.mainloop()
