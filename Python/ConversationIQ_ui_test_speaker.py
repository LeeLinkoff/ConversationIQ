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

import os

def load_env(path=None):
    """Load KEY=value pairs from a .env file. Returns a dict."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    env = {}
    if not os.path.exists(path):
        return env
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            env[key.strip()] = val.strip().strip('"').strip("'")
    return env

TARGET_RATE = 16000
CHANNELS = 1
CHUNK_MS = 250
NATIVE_RATE = None
audio_queue = queue.Queue()
level_queue = queue.Queue(maxsize=10)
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
    # Compute RMS for VU meter
    rms = float(np.sqrt(np.mean(indata**2)))
    try:
        level_queue.put_nowait(rms)
    except queue.Full:
        pass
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

async def deepgram_stream(dg_key, on_transcript, on_status, on_error, on_log=None):
    def log(msg):
        if on_log:
            on_log(msg)
    global ws_conn, running
    url = (
        "wss://api.deepgram.com/v1/listen"
        "?model=nova-2&language=en&punctuate=true"
        "&interim_results=true&smart_format=true"
        f"&encoding=linear16&sample_rate={TARGET_RATE}"
        f"&channels={CHANNELS}&endpointing=800"
    )
    log(f"Connecting to Deepgram: {url}")
    try:
        async with websockets.connect(
            url,
            additional_headers={"Authorization": f"Token {dg_key}"}
        ) as ws:
            ws_conn = ws
            on_status("Connected. Listening...")
            log("WebSocket connected.")

            async def sender():
                sent = 0
                while running:
                    try:
                        chunk = await asyncio.get_event_loop().run_in_executor(
                            None, lambda: audio_queue.get(timeout=0.5)
                        )
                        pcm = (chunk * 32767).astype(np.int16)
                        await ws.send(pcm.tobytes())
                        sent += 1
                        if sent % 40 == 0:
                            log(f"Sent {sent} audio chunks ({sent * CHUNK_MS}ms)")
                    except queue.Empty:
                        continue
                    except asyncio.CancelledError:
                        log("Sender cancelled.")
                        break
                    except Exception as e:
                        log(f"Sender error: {e}")
                        break

            async def receiver():
                try:
                    async for message in ws:
                        if not running:
                            break
                        try:
                            msg = json.loads(message)
                            if msg.get('type') == 'Results':
                                alt = msg.get('channel', {}).get('alternatives', [{}])[0]
                                text = alt.get('transcript', '')
                                is_final = msg.get('is_final', False)
                                conf = alt.get('confidence', 0)
                                if text:
                                    log(f"{'FINAL' if is_final else 'interim'} conf={conf:.2f}: {text}")
                                    on_transcript(text, is_final)
                            else:
                                log(f"DG msg type={msg.get('type')} {json.dumps(msg)[:120]}")
                        except Exception as e:
                            log(f"Receiver parse error: {e}")
                except asyncio.CancelledError:
                    log("Receiver cancelled.")

            try:
                await asyncio.gather(sender(), receiver())
            except asyncio.CancelledError:
                log("Stream gather cancelled.")
    except asyncio.CancelledError:
        log("deepgram_stream cancelled.")
    except Exception as e:
        log(f"deepgram_stream exception: {e}")
        on_error(f"Deepgram error: {e}")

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
        self.vu_var = tk.IntVar(value=0)
        self.vu_style = ttk.Style()
        self.vu_style.configure("VU0.Horizontal.TProgressbar",
                                troughcolor="#e5e7eb", background="#22c55e", thickness=18)
        self.build_ui()
        env = load_env()
        if env.get("DEEPGRAM_API_KEY"):
            self.dg_key.insert(0, env["DEEPGRAM_API_KEY"])
        if env.get("OPENAI_API_KEY"):
            self.oai_key.insert(0, env["OPENAI_API_KEY"])
        if env.get("PROMPT"):
            self.system_prompt.delete("1.0", tk.END)
            self.system_prompt.insert("1.0", env["PROMPT"])
        else:
            self.system_prompt.insert("1.0","You are listening to a live conversation. Answer questions about what you hear. Be concise.  dont repaet what they say.  give me consie answers to questions. you give me concise concreate answersmto technical questions they ask. you ANSWER QUESTIONS BY GIVING ME ANSWERS YOU LOOK UP")
        self.devices = find_stereo_mix()
        for idx, name in self.devices:
            self.device_var.set(name)
            self.device_combo['values'] = [n for _, n in self.devices]
            break
        self.poll_level()

    def build_ui(self):
        pad = {"padx": 8, "pady": 4}

        # Keys frame
        keys_frame = tk.LabelFrame(self.root, text="API Keys", padx=8, pady=6)
        keys_frame.pack(fill=tk.X, padx=10, pady=(10,0))
        keys_frame.columnconfigure(1, weight=1)

        tk.Label(keys_frame, text="Deepgram key:").grid(row=0, column=0, sticky='w')
        self.dg_key = tk.Entry(keys_frame, show="*")
        self.dg_key.grid(row=0, column=1, padx=6, pady=2, sticky='ew')
        self.dg_show = tk.BooleanVar(value=False)
        tk.Checkbutton(keys_frame, text="Show", variable=self.dg_show,
                       command=lambda: self.dg_key.config(show="" if self.dg_show.get() else "*")
                       ).grid(row=0, column=2, padx=(0,4))

        tk.Label(keys_frame, text="OpenAI key:").grid(row=1, column=0, sticky='w')
        self.oai_key = tk.Entry(keys_frame, show="*")
        self.oai_key.grid(row=1, column=1, padx=6, pady=2, sticky='ew')
        self.oai_show = tk.BooleanVar(value=False)
        tk.Checkbutton(keys_frame, text="Show", variable=self.oai_show,
                       command=lambda: self.oai_key.config(show="" if self.oai_show.get() else "*")
                       ).grid(row=1, column=2, padx=(0,4))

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

        # Test text-to-speech
        test_frame = tk.LabelFrame(self.root, text="Test", padx=8, pady=6)
        test_frame.pack(fill=tk.X, padx=10, pady=(6,0))
        test_frame.columnconfigure(0, weight=1)

        self.test_text = tk.Entry(test_frame, font=("", 11))
        self.test_text.grid(row=0, column=0, padx=(0, 6), pady=2, sticky='ew')

        self.speak_btn = tk.Button(
            test_frame, text="🔊", font=("Segoe UI Emoji", 14), width=3,
            command=self.speak_test_text
        )
        self.speak_btn.grid(row=0, column=1, pady=2)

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

        # Verbose toggle in ctrl_frame (already packed above, add before status label)
        self.verbose_var = tk.BooleanVar(value=False)
        tk.Checkbutton(ctrl_frame, text="Verbose log", variable=self.verbose_var,
                       font=("", 10)).pack(side=tk.LEFT, padx=(8, 0))

        self.status_var = tk.StringVar(value="Not running")
        tk.Label(ctrl_frame, textvariable=self.status_var, fg="#666").pack(side=tk.LEFT, padx=16)

        # VU meter
        vu_frame = tk.Frame(self.root)
        vu_frame.pack(fill=tk.X, padx=10, pady=(0, 4))
        tk.Label(vu_frame, text="Audio level:", font=("", 9), fg="#555").pack(side=tk.LEFT, padx=(0, 6))
        self.vu_bar = ttk.Progressbar(vu_frame, variable=self.vu_var, maximum=100,
                                      style="VU0.Horizontal.TProgressbar",
                                      orient=tk.HORIZONTAL, length=400)
        self.vu_bar.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Tabbed panels
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        tab_transcript = tk.Frame(notebook)
        notebook.add(tab_transcript, text="Live Transcript")
        self.transcript_box = scrolledtext.ScrolledText(tab_transcript, wrap=tk.WORD, font=("", 11))
        self.transcript_box.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        tab_gpt = tk.Frame(notebook)
        notebook.add(tab_gpt, text="ChatGPT Response")
        self.response_box = scrolledtext.ScrolledText(tab_gpt, wrap=tk.WORD, font=("", 11))
        self.response_box.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        tab_log = tk.Frame(notebook)
        notebook.add(tab_log, text="Verbose Log")
        log_ctrl = tk.Frame(tab_log)
        log_ctrl.pack(fill=tk.X, padx=4, pady=(4, 0))
        tk.Button(log_ctrl, text="Clear log", font=("", 9),
                  command=lambda: self.log_box.delete("1.0", tk.END)).pack(side=tk.LEFT)
        self.log_box = scrolledtext.ScrolledText(tab_log, wrap=tk.WORD, font=("Courier", 9),
                                                 fg="#cdd6f4", bg="#1e1e2e")
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def speak_test_text(self):
        text = self.test_text.get().strip()
        if not text:
            self.show_alert("Enter text to speak.")
            return

        # Use Windows' built-in SpeechSynthesizer; no extra Python package required.
        safe_text = text.replace("'", "''")
        command = (
            "Add-Type -AssemblyName System.Speech; "
            "$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$speaker.Speak('{safe_text}')"
        )
        threading.Thread(
            target=lambda: subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                creationflags=subprocess.CREATE_NO_WINDOW
            ),
            daemon=True
        ).start()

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
            self.show_alert("Enter a Deepgram API key before starting.")
            return

        device_idx = self.get_device_idx()
        if device_idx is None:
            self.show_alert("No audio device selected.")
            return

        device_info = sd.query_devices(device_idx)
        NATIVE_RATE = int(device_info['default_samplerate'])
        CHUNK_FRAMES = int(NATIVE_RATE * CHUNK_MS / 1000)

        running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.set_status(f"Connecting... ({device_info['name']} @ {NATIVE_RATE}Hz)")
        self.log(f"Starting. Device: {device_info['name']} native={NATIVE_RATE}Hz target={TARGET_RATE}Hz chunk={CHUNK_FRAMES}frames")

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
        self.log("Audio stream started.")

        # Start asyncio loop in background thread
        loop = asyncio.new_event_loop()
        loop_thread = threading.Thread(
            target=lambda: loop.run_until_complete(
                deepgram_stream(dg_key, self.on_transcript, self.set_status, self.show_alert, self.log)
            ),
            daemon=True
        )
        loop_thread.start()

    def stop(self):
        global running, stream
        running = False
        self.log("Stop requested.")
        if stream:
            try: stream.stop(); stream.close()
            except: pass
            stream = None
        if loop and loop.is_running():
            def cancel_all():
                for task in asyncio.all_tasks(loop):
                    task.cancel()
            loop.call_soon_threadsafe(cancel_all)
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.vu_var.set(0)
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
            self.show_alert("No transcript yet. Start listening first.")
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

    def set_status(self, msg):
        self.root.after(0, lambda: self.status_var.set(msg))

    def log(self, msg):
        """Write to verbose log tab if verbose is enabled."""
        if not self.verbose_var.get():
            return
        import datetime
        ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        def _write():
            self.log_box.insert(tk.END, f"[{ts}] {msg}\n")
            self.log_box.see(tk.END)
        self.root.after(0, _write)

    def show_alert(self, msg):
        """Show a modal error/alert popup."""
        def _show():
            dlg = tk.Toplevel(self.root)
            dlg.title("Alert")
            dlg.resizable(False, False)
            dlg.grab_set()
            dlg.transient(self.root)
            tk.Label(dlg, text=msg, wraplength=380, justify=tk.LEFT,
                     padx=20, pady=16, font=("", 11)).pack()
            tk.Button(dlg, text="OK", width=10, command=dlg.destroy,
                      bg="#2563eb", fg="white", font=("", 11, "bold"),
                      padx=8, pady=4).pack(pady=(0, 14))
            dlg.update_idletasks()
            # Center over parent
            pw = self.root.winfo_width(); ph = self.root.winfo_height()
            px = self.root.winfo_rootx(); py = self.root.winfo_rooty()
            dw = dlg.winfo_reqwidth(); dh = dlg.winfo_reqheight()
            dlg.geometry(f"+{px + (pw - dw)//2}+{py + (ph - dh)//2}")
        self.root.after(0, _show)

    def poll_level(self):
        """Drain level_queue and update VU meter, called every 50ms."""
        peak = 0.0
        try:
            while True:
                peak = max(peak, level_queue.get_nowait())
        except queue.Empty:
            pass
        # Scale RMS: typical speech peaks around 0.05-0.3; clamp to 100
        level_pct = min(100, int(peak * 500))
        self.vu_var.set(level_pct)
        # Color: green -> yellow -> red
        if level_pct < 60:
            color = "#22c55e"
        elif level_pct < 85:
            color = "#eab308"
        else:
            color = "#ef4444"
        self.vu_bar.configure(style=f"VU{level_pct}.Horizontal.TProgressbar")
        self.vu_style.configure(f"VU{level_pct}.Horizontal.TProgressbar",
                                troughcolor="#e5e7eb", background=color, thickness=18)
        self.root.after(50, self.poll_level)

    def clear(self):
        self.transcript_text = ""
        self.conversation_history = []
        self.transcript_box.delete("1.0", tk.END)
        self.response_box.delete("1.0", tk.END)

if __name__ == '__main__':
    root = tk.Tk()
    app = App(root)
    root.mainloop()
