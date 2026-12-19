"""Read single files out of a huge remote zip without downloading all of it.

A zip keeps its table of contents at the END of the file, and every member
can be located by offset. With HTTP Range requests we fetch only the bytes
we need: the table of contents (a few MB) plus the members we ask for.

    from scripts.remote_zip import open_remote_zip
    z = open_remote_zip(URL)
    z.namelist()
    z.read("cubicasa5k/high_quality/123/F1_original.png")
"""
from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
import zipfile


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])
            self.url = r.url            # follow redirects once
        self.pos = 0
        self.requests = 0
        self.bytes_fetched = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(6):   # Zenodo rate-limits (429) and sometimes 5xx: back off and retry
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise IOError(f"server ignored Range request (status {r.status})")
                    data = r.read()
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                    raise
                time.sleep(int(e.headers.get("Retry-After") or 2 ** (attempt + 1)))
        n = len(data)
        b[:n] = data
        self.pos += n
        self.requests += 1
        self.bytes_fetched += n
        return n


def open_remote_zip(url: str, buffer: int = 4 * 1024 * 1024) -> zipfile.ZipFile:
    raw = HttpRangeFile(url)
    z = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=buffer))
    z.raw = raw  # keep a handle for stats
    return z
