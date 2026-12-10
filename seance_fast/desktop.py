"""Standalone native desktop window launcher for SEANCE 2.0 (pywebview + PyInstaller)."""
from __future__ import annotations

import argparse
import multiprocessing
import threading
import webbrowser

from . import __version__
from .lexicons import default_data_dir
from .ui import INDEX_HTML_PATH, create_server, set_webview_window


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="SEANCE_Fast",
        description="Launch SEANCE-Fast Desktop Studio.",
    )
    p.add_argument("--browser", action="store_true", help="Open in default web browser instead of native desktop window")
    p.add_argument("--check", action="store_true", help="Verify bundled static UI and lexicon discovery, then exit")
    return p


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = build_parser().parse_args(argv)

    if args.check:
        has_html = INDEX_HTML_PATH.is_file()
        try:
            dd = str(default_data_dir())
            has_lex = True
        except FileNotFoundError:
            dd = ""
            has_lex = False
        try:
            import webview  # noqa: F401
            has_wv = True
        except Exception:
            has_wv = False
        print(
            f"SEANCE_Fast version={__version__} html={has_html} lexicons={has_lex} webview={has_wv} data_dir={dd}",
            flush=True,
        )
        return 0 if has_html else 1

    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        if not args.browser:
            try:
                import webview

                win = webview.create_window(
                    "SEANCE-Fast — Psycholinguistic Scoring Instrument",
                    url,
                    width=1260,
                    height=840,
                    min_size=(960, 680),
                )
                set_webview_window(win)
                webview.start()
                return 0
            except Exception:
                pass

        print(f"SEANCE-Fast running at {url} (Ctrl+C to stop)", flush=True)
        webbrowser.open(url)
        srv_thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        set_webview_window(None)
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
