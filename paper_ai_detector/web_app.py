"""In-memory upload and scan dashboard using the Python standard library."""
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import PureWindowsPath

from .engine import DOMAINS, scan
from .html_report import CSS, report_html
from .ingest import from_bytes, from_text

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ProseShield · Scan a paper</title><style>""" + CSS + """iframe{width:100%;height:80vh;border:1px solid var(--line)}#status{min-height:1.5em}</style>
<header><div><p>ProseShield v2.2</p><h1>Scan a scientific paper</h1><p>Offline CPU analysis of sentence rhythm and local authorship signals.</p></div></header>
<main><form id="scan"><label for="file">Upload a paper</label><input type="file" id="file" accept=".pdf,.docx,.xml,.tex,.md,.txt">
<label for="text">Or paste manuscript text</label><textarea id="text" rows="7" placeholder="Paste four or more English narrative sentences"></textarea>
<label for="discipline">Discipline</label><select id="discipline">""" + "".join("<option"+(" selected" if d=="CompAI" else "")+">"+d+"</option>" for d in DOMAINS) + """</select>
<label for="mode">Localization window</label><select id="mode"><option value="floor">6 sentences · floor</option><option value="fine">10 sentences · fine</option>
<option value="min_reliable" selected>16 sentences · minimum reliable</option><option value="section">24 sentences · section</option></select>
<p><button id="submit">Scan paper</button></p></form><p role="status" id="status"></p><div hidden id="output"><p><a id="json" download="paper-scan.json">Download JSON</a> ·
<a id="html" download="paper-report.html">Download HTML</a></p><iframe title="Interactive manuscript report" sandbox="allow-scripts"></iframe></div></main>
<script>
const get=id=>document.getElementById(id);
get('scan').onsubmit=async e=>{
 e.preventDefault();
 const file=get('file').files[0], text=get('text').value.trim();
 if(Boolean(file)===Boolean(text)){get('status').textContent='Choose one file or enter pasted text.';return;}
 get('submit').disabled=true;get('status').textContent='Scanning on CPU…';get('output').hidden=true;
 try{
  const payload={discipline:get('discipline').value,window_mode:get('mode').value};
  if(file){payload.filename=file.name;payload.file_base64=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.onerror=reject;r.readAsDataURL(file)});}
  else payload.text=text;
  const res=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data=await res.json();if(!res.ok)throw Error(data.error);
  for(const [id,bytes,type] of [['json',JSON.stringify(data.result,null,2),'application/json'],['html',data.html,'text/html']]){
   const a=get(id);if(a.href.startsWith('blob:'))URL.revokeObjectURL(a.href);a.href=URL.createObjectURL(new Blob([bytes],{type}));
  }
  document.querySelector('iframe').srcdoc=data.html;get('output').hidden=false;get('status').textContent='Scan complete.';
 }catch(err){get('status').textContent=err.message;}finally{get('submit').disabled=false;}
};
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def send_data(self, code, content, mime="application/json"):
        raw = content.encode("utf8") if isinstance(content, str) else json.dumps(content, allow_nan=False).encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self.send_data(200, {"status":"ok", "device":"cpu"})
        elif self.path == "/":
            self.send_data(200, PAGE, "text/html")
        else:
            self.send_data(404, {"error":"Unknown path"})

    def do_POST(self):
        if self.path != "/api/scan":
            return self.send_data(404, {"error":"Unknown path"})
        if self.headers.get_content_type() != "application/json":
            return self.send_data(415, {"error":"Expected a JSON scan request"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 96*1024*1024:
                return self.send_data(413, {"error":"Upload limit is 96 MiB of JSON"})
            data = json.loads(self.rfile.read(n))
            if not isinstance(data,dict) or bool(data.get("text")) == bool(data.get("file_base64")):
                raise ValueError("Provide text or one encoded file")
            if data.get("file_base64"):
                if not isinstance(data.get("file_base64"), str) or not isinstance(data.get("filename"), str) or not data["filename"].strip():
                    raise ValueError("Uploaded file requires non-empty filename and base64 payload")
                raw = base64.b64decode(data["file_base64"],validate=True)
                paper = from_bytes(raw, PureWindowsPath(data["filename"]).name)
            else:
                if not isinstance(data.get("text"), str):
                    raise ValueError("text must be a string")
                paper = from_text(data["text"])
            result = scan(paper, **{k:data[k] for k in ("discipline","window_mode","window_sents","stride") if k in data})
            self.send_data(200, dict(result=result, html=report_html(result)))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            self.send_data(400, {"error":str(exc)})
        except Exception:
            self.send_data(422, {"error":"Could not parse or score this manuscript."})


def serve(host="127.0.0.1", port=8765):
    from .engine import default_detector
    default_detector()
    with HTTPServer((host, port), Handler) as server:
        print(f"ProseShield dashboard at http://{host}:{server.server_port}/", flush=True)
        server.serve_forever()

