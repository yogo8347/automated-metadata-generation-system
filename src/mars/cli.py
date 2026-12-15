"""Command line: `mars extract FILE...`, `mars serve`."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .extract import MarsError
from .pipeline import generate_metadata


def _extract(args) -> int:
    rc = 0
    results = []
    for path in args.files:
        try:
            r = generate_metadata(path, backend=args.backend, ocr=not args.no_ocr)
        except MarsError as e:
            print(f"error: {e}", file=sys.stderr)
            rc = 1
            continue
        for w in r["warnings"]:
            print(f"warning: {os.path.basename(path)}: {w}", file=sys.stderr)
        results.append(r)
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(path))[0] + ".metadata.json")
            with open(out, "w", encoding="utf-8") as f:
                json.dump(r, f, indent=2, ensure_ascii=False)
            print(f"wrote {out}", file=sys.stderr)
    if not args.out_dir and results:
        data = results[0] if len(results) == 1 else results
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(data, indent=2, ensure_ascii=False))
    return rc


def _serve(args) -> int:
    try:
        import gradio as gr
    except ImportError:
        print("error: the web UI needs `pip install 'mars-metadata[ui]'`.", file=sys.stderr)
        return 1

    def run(file, backend):
        if file is None:
            raise gr.Error("Please upload a .pdf, .docx or .txt file.")
        try:
            return generate_metadata(getattr(file, "name", file), backend=backend)
        except MarsError as e:
            raise gr.Error(str(e))

    with gr.Blocks(title="MARS metadata") as demo:
        gr.Markdown("# MARS: automated metadata\nUpload a PDF, DOCX or TXT file. "
                    "`gemini` needs GOOGLE_API_KEY set in the environment that started this server.")
        f = gr.File(label="Document", file_types=[".pdf", ".docx", ".txt"])
        b = gr.Radio(["offline", "gemini"], value="offline", label="Backend")
        out = gr.JSON(label="Metadata")
        gr.Button("Generate").click(run, [f, b], out)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mars", description="Generate structured metadata for PDF, DOCX and TXT files.")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="extract metadata from one or more files (JSON to stdout, or --out-dir)")
    e.add_argument("files", nargs="+")
    e.add_argument("--backend", choices=["offline", "gemini"], default="offline",
                   help="offline: heuristics, no network (default). gemini: needs GOOGLE_API_KEY")
    e.add_argument("--no-ocr", action="store_true", help="never OCR scanned pages")
    e.add_argument("--out-dir", help="write <name>.metadata.json files here instead of printing")
    e.set_defaults(fn=_extract)
    s = sub.add_parser("serve", help="start the Gradio web UI (local only unless --share)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--share", action="store_true", help="create a public gradio.live link (off by default)")
    s.set_defaults(fn=_serve)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
