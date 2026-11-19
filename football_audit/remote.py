"""Give zipfile seek/read access to a pinned HTTP archive using exact ranges."""

import io
import os
import urllib.request


class RangeReader(io.BufferedIOBase):
    def __init__(self, url: str, size: int) -> None:
        super().__init__()
        self.url = url
        self.size = size
        self.position = 0
        self.remaining = 32 * 1024 * 1024  # Enough for the directory and one compressed label.

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        try:
            base = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[whence]
        except KeyError as exc:
            raise ValueError(f"Invalid whence value: {whence}") from exc
        if base + offset < 0:
            raise OSError("Cannot seek before the archive")
        self.position = base + offset
        return self.position

    def read(self, size: int | None = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        available = max(0, self.size - self.position)
        length = available if size is None or size < 0 else min(size, available)
        if length == 0:
            return b""
        if length > self.remaining:
            raise ValueError("Archive request exceeds the 32 MiB transfer budget")
        start = self.position
        end = start + length - 1
        # The host redirects to a signed URL. Give each range a distinct cache key.
        request = urllib.request.Request(
            f"{self.url}?range={start}-{end}",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            expected = f"bytes {start}-{end}/{self.size}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError(
                    "Server did not return the requested byte range for the pinned ZIP"
                )
            block: bytes = response.read(length)
            if len(block) != length:
                raise ValueError("Short response for requested byte range")
        self.remaining -= length
        self.position += length
        return block
