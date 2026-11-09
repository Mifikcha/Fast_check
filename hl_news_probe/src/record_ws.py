"""Live recorder: Hyperliquid public websocket, xyz HIP-3 markets (l2Book, trades, activeAssetCtx).

Public data only, no keys. l2Book and activeAssetCtx are decimated to one record per coin per DECIM s;
trades are kept in full. Output: data/raw/ws/YYYYMMDD/HH_<channel>.jsonl.gz (UTC hour), each line
{"t": local_recv_ms, "d": <message data>}.
Usage: python -I record_ws.py <out_root> <coins_file>
"""
import asyncio, gzip, json, sys, time
from pathlib import Path

import websockets

URL = "wss://api.hyperliquid.xyz/ws"
DECIM = 2.0
OUT, COINS = Path(sys.argv[1]), Path(sys.argv[2]).read_text().split()


class Sink:
    def __init__(self):
        self.files, self.hour = {}, None

    def write(self, ch, rec):
        h = time.strftime("%Y%m%d/%H", time.gmtime())
        if h != self.hour:
            for f in self.files.values():
                f.close()
            self.files, self.hour = {}, h
        f = self.files.get(ch)
        if f is None:
            p = OUT / f"{h}_{ch}.jsonl.gz"
            p.parent.mkdir(parents=True, exist_ok=True)
            f = self.files[ch] = gzip.open(p, "at")
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def flush(self):
        for f in self.files.values():
            f.flush()


async def run(sink):
    last = {}
    async with websockets.connect(URL, max_size=2**24, ping_interval=None) as ws:
        for c in COINS:
            for t in ("l2Book", "trades", "activeAssetCtx"):
                await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": t, "coin": c}}))
        next_ping = next_flush = time.time()
        while True:
            now = time.time()
            if now >= next_ping:
                await ws.send('{"method":"ping"}')
                next_ping = now + 30
            if now >= next_flush:
                sink.flush()
                next_flush = now + 60
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
            ch, d = msg.get("channel"), msg.get("data")
            if ch in ("l2Book", "activeAssetCtx"):
                key = (ch, d.get("coin"))
                if now - last.get(key, 0) < DECIM:
                    continue
                last[key] = now
            elif ch != "trades":
                continue
            sink.write(ch, {"t": int(now * 1000), "d": d})


async def main():
    sink = Sink()
    while True:
        try:
            await run(sink)
        except Exception as e:  # reconnect on any drop; gap is visible in the data
            sink.write("errors", {"t": int(time.time() * 1000), "e": repr(e)})
            sink.flush()
            await asyncio.sleep(5)


asyncio.run(main())
