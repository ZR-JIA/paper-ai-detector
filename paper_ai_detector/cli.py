import argparse
import csv
import json
from pathlib import Path
import sys

from . import ROOT
from .mcp_server import DISCIPLINES, WINDOW_MODES


def output(path, protected_inputs=()):
    p = Path(path).resolve()
    for src in protected_inputs:
        sp = Path(src).resolve()
        if p == sp or (p.is_file() and sp.is_file() and p.samefile(sp)):
            raise ValueError(f"Refusing to overwrite input file: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="paper_ai_detector")
    sub = parser.add_subparsers(dest="command",required=True)
    one = sub.add_parser("scan",help="Score one paper")
    one.add_argument("input_file",type=Path)
    one.add_argument("--json-out")
    one.add_argument("--html-out")
    batch = sub.add_parser("batch",help="Score supported files under one directory")
    batch.add_argument("input_dir",type=Path)
    batch.add_argument("--out-dir",required=True,type=Path)
    batch.add_argument("--html", "--html-reports", action="store_true",help="Also export an HTML report for each paper")
    for p in (one,batch):
        p.add_argument("--discipline",choices=DISCIPLINES,default="CompAI")
        p.add_argument("--window-mode",choices=WINDOW_MODES,default="min_reliable")
        p.add_argument("--window-sents",type=int)
        p.add_argument("--stride",type=int)
    web = sub.add_parser("serve",help="Open a local HTTP listener")
    web.add_argument("--host",default="127.0.0.1")
    web.add_argument("--port",type=int,default=8765)
    sub.add_parser("mcp", help="Run stdio MCP server for agent integration")
    args = parser.parse_args(argv)
    try:
        if args.command == "mcp":
            from .mcp_server import run_stdio
            return run_stdio()
        if args.command == "serve":
            from .web_app import serve
            serve(args.host,args.port)
            return 0
        from .engine import check_options, scan
        from .html_report import report_html
        from .ingest import FORMATS, read_document

        opts = {k:getattr(args,k) for k in ("discipline","window_mode","window_sents","stride")}
        check_options(opts["window_mode"], opts["window_sents"], opts["stride"])
        if args.command == "scan":
            result = scan(read_document(args.input_file),**opts)
            if args.html_out:
                output(args.html_out, (args.input_file,)).write_text(report_html(result),encoding="utf8")
            if args.json_out:
                output(args.json_out, (args.input_file,)).write_text(encode(result),encoding="utf8")
            else:
                print(encode(result))
            return 0
        if not args.input_dir.is_dir():
            raise ValueError("Input directory does not exist")
        out = output(args.out_dir/"batch_summary.csv").parent
        items = []
        failed = False
        for path in sorted(p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in FORMATS):
            name = path.relative_to(args.input_dir)
            row = {"file":name.as_posix()}
            try:
                result = scan(read_document(path),**opts)
                doc, loc = result["document_level"],result["segment_localization"]
                row.update({k:doc[k] for k in ("status","routed_ai_prob","risk_tier")})
                row.update({k:loc[k] for k in ("ai_flagged_sentence_rate_1pct","ai_flagged_sentence_rate_5pct")})
                if args.html:
                    target=output(out/"reports"/name.parent/(name.name+".html"))
                    target.write_text(report_html(result),encoding="utf8")
            except Exception as exc:
                row.update(status="ERROR", error=str(exc))
                failed=True
            items.append(row)
        (out/"batch_summary.json").write_text(encode(items),encoding="utf8")
        fields=["file","status","routed_ai_prob","risk_tier","ai_flagged_sentence_rate_1pct","ai_flagged_sentence_rate_5pct","error"]
        with (out/"batch_summary.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(items)
        return int(failed)
    except (OSError,ValueError,RuntimeError) as exc:
        parser.exit(2,f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())

