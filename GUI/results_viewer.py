"""Open existing local results in the desktop browser."""
import base64
from pathlib import Path
import platform
import subprocess
import webbrowser

def open_viewer(path):
    """Open the local HTML in the desktop browser, including Windows from WSL."""
    path = Path(path).resolve()
    try:
        if "microsoft" in platform.release().lower():
            windows_path = subprocess.check_output(["wslpath", "-w", str(path)],
                                                   text=True, timeout=10).strip()
            encoded = base64.b64encode(windows_path.encode("utf-8")).decode("ascii")
            # Base64 avoids treating a filesystem path as PowerShell source.
            script = ("$viewerPath = [Text.Encoding]::UTF8.GetString("
                      f"[Convert]::FromBase64String('{encoded}')); "
                      "Start-Process -FilePath $viewerPath")
            subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                           check=True, capture_output=True, timeout=15)
            return True
        return bool(webbrowser.open(path.as_uri()))
    except (OSError, subprocess.SubprocessError):
        return False

