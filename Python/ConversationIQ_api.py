#!/usr/bin/env python3
"""
WASAPI loopback transcription - captures speaker output directly.
No VB-Cable needed.
"""

import asyncio
import json
import threading
import queue
import sys
import signal
import subprocess

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "--break-system-packages", "-q"])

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

DEEPGRAM_API_KEY = input("Enter your Deepgram API key: ").strip()
TARGET_RATE = 16000
CHANNELS = 1
CHUNK_MS = 250

audio_queue = queue.Queue()
running = True

def find_wasapi_loopback():
    """Find the WASAPI loopback device for the default speaker output."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    
    # Find WASAPI host API index
    wasapi_idx = None
    for i, api in enumerate(hostapis):
        if 'wasapi' in api['name'].lower():
            wasapi_idx = i
            break
    
    if wasapi_idx is None:
        print("WASAPI not found, falling back to Stereo Mix search")
        for i, d in enumerate(devices):
            if d['max_input_channels'] > 0 and 'stereo mix' in d['name'].lower():
                return i
        return None

    # Find default output device's loopback counterpart
    default_out = sd.query_devices(kind='output')
    print(f"Default output device: {default_out['name']}")

    # Look for a WASAPI loopback input matching the default output
    for i, d in enumerate(devices):
        if d['hostapi'] == wasapi_idx and d['max_input_channels'] > 0:
            if default_out['name'].lower() in d['name'].lower() or 'loopback' in d['name'].lower():
                print(f"Found WASAPI loopback: [{i}] {d['name']}")
                return i

    # Fall back: list all WASAPI input devices and pick first
    print("\nWASAPI input devices:")
    wasapi_inputs = []
    for i, d in enumerate(devices):
        if d['hostapi'] == wasapi_idx and d['max_input_channels'] > 0:
            print(f"  [{i}] {d['name']}")
            wasapi_inputs.append(i)
            if 'stereo mix' in d['name'].lower():
                print(f"  --> Auto-selecting Stereo Mix")
                return i

    if wasapi_inputs:
        print(f"Auto-selecting first WASAPI input: {devices[wasapi_inputs[0]]['name']}")
        return wasapi_inputs[0]

    return None

NATIVE_RATE = None

def audio_callback(indata, frames, time, status):
    if status:
        print(f"Audio: {status}", flush=True)
    # Resample from native rate to 16000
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

async def transcribe(device_idx):
    url = (
        "wss://api.deepgram.com/v1/listen"
        "?model=nova-2"
        "&language=en"
        "&punctuate=true"
        "&interim_results=true"
        "&smart_format=true"
        f"&encoding=linear16"
        f"&sample_rate={TARGET_RATE}"
        f"&channels={CHANNELS}"
        "&endpointing=800"
    )

    print(f"\nConnecting to Deepgram...")
    async with websockets.connect(
        url,
        additional_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"}
    ) as ws:
        print("Connected. Transcribing everything playing through your speakers...\n")
        print("-" * 60)

        async def sender():
            loop = asyncio.get_event_loop()
            while running:
                try:
                    chunk = await loop.run_in_executor(None, lambda: audio_queue.get(timeout=1.0))
                    pcm = (chunk * 32767).astype(np.int16)
                    await ws.send(pcm.tobytes())
                except queue.Empty:
                    continue
                except Exception as e:
                    if running:
                        print(f"Sender error: {e}")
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
                            if is_final:
                                print(f"\n{text}", flush=True)
                            else:
                                print(f"  {text}...", end='\r', flush=True)
                except Exception as e:
                    if running:
                        print(f"Receiver error: {e}")

        await asyncio.gather(sender(), receiver())

def main():
    global running

    print("Finding audio loopback device...")
    device_idx = find_wasapi_loopback()

    if device_idx is None:
        print("\nERROR: Could not find a loopback or Stereo Mix device.")
        print("Enable Stereo Mix in Windows Sound settings and try again.")
        sys.exit(1)

    devices = sd.query_devices()
    print(f"\nCapturing from: {devices[device_idx]['name']}")
    print("Press Ctrl+C to stop.\n")

    def signal_handler(sig, frame):
        global running
        running = False
        print("\nStopped.")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    global NATIVE_RATE
    device_info = sd.query_devices(device_idx)
    NATIVE_RATE = int(device_info['default_samplerate'])
    CHUNK_FRAMES = int(NATIVE_RATE * CHUNK_MS / 1000)
    print(f"Device native sample rate: {NATIVE_RATE}Hz")

    with sd.InputStream(
        device=device_idx,
        channels=CHANNELS,
        samplerate=NATIVE_RATE,
        dtype='float32',
        blocksize=CHUNK_FRAMES,
        callback=audio_callback
    ):
        asyncio.run(transcribe(device_idx))

if __name__ == '__main__':
    main()
