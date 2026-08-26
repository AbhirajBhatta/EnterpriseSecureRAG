"""SecureHybridRAG initial review demo. Run: python app.py"""
from __future__ import annotations
import html,json,math,os,re
from collections import Counter
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError,URLError
from urllib.parse import parse_qs,urlparse
from urllib.request import Request,urlopen

ROOT=Path(__file__).parent; DOCS=ROOT/'data'/'policies'; LOGS=ROOT/'data'/'audit_logs'; TOK=re.compile(r'[a-zA-Z0-9]+')
ROLES={'support':'Customer Support Officer','compliance':'Compliance Manager'}
RESTRICTED={'02_aml_red_flags.md':{'compliance'},'07_compliance_incident.md':{'compliance'}}
def load_local_env():
 """Load local configuration without overriding variables supplied by the shell."""
 path=ROOT/'.env'
 # Compatibility for the current setup: the configured key was placed in the
 # template file. Prefer .env, but use the template only until it is moved.
 if not path.exists(): path=ROOT/'.env.example'
 if not path.exists(): return
 for line in path.read_text(encoding='utf8').splitlines():
  line=line.strip()
  if not line or line.startswith('#') or '=' not in line: continue
  key,value=line.split('=',1); os.environ.setdefault(key.strip(),value.strip().strip('"').strip("'"))
load_local_env()
def words(text): return TOK.findall(text.lower())
def chunks(path,size=110):
 raw=path.read_text(encoding='utf8'); title=next((x[2:] for x in raw.splitlines() if x.startswith('# ')),path.stem); ps=[x.strip() for x in raw.split('\n\n') if x.strip() and not x.startswith('# ')]
 out=[]; buf=[]; count=0
 for p in ps:
  n=len(words(p))
  if buf and count+n>size: out.append('\n\n'.join(buf));buf=[];count=0
  buf.append(p);count+=n
 if buf: out.append('\n\n'.join(buf))
 return [{'id':f'{path.stem}-{i+1}','title':title,'file':path.name,'text':t,'roles':sorted(RESTRICTED.get(path.name,set(ROLES)))} for i,t in enumerate(out)]
class Hybrid:
 def __init__(self,data):
  self.data=data;self.counts=[Counter(words(x['text'])) for x in data];self.lengths=[sum(x.values()) for x in self.counts];self.avg=sum(self.lengths)/len(self.lengths);df=Counter()
  for c in self.counts:df.update(c)
  self.idf={t:math.log((len(data)+1)/(n+1))+1 for t,n in df.items()};self.bidf={t:math.log(1+(len(data)-n+.5)/(n+.5)) for t,n in df.items()}
 def search(self,q,role,limit=3):
  allowed=[i for i,x in enumerate(self.data) if role in x['roles']];qc=Counter(words(q));qv={t:n/(math.sqrt(sum(x*x for x in qc.values()))or 1)*self.idf.get(t,0) for t,n in qc.items()}; vr=[];br=[]
  for i in allowed:
   c=self.counts[i];dv={t:n/(math.sqrt(sum(x*x for x in c.values()))or 1)*self.idf.get(t,0) for t,n in c.items()};v=sum(qv.get(t,0)*x for t,x in dv.items())/((math.sqrt(sum(x*x for x in qv.values()))or 1)*(math.sqrt(sum(x*x for x in dv.values()))or 1));b=sum(self.bidf.get(t,0)*(f*2.5)/(f+1.5*(.25+.75*self.lengths[i]/self.avg)) for t in qc if (f:=c.get(t,0)));vr.append((v,i));br.append((b,i))
  # In the initial security-first demo, a non-zero BM25 match is required.
  # This avoids presenting an unrelated answer when a restricted term is absent
  # from the selected role's permitted corpus.
  if not any(score > 0 for score, _ in br): return []
  fused={}
  for name,ranked in [('vector',vr),('bm25',br)]:
   for rank,(score,i) in enumerate(sorted(ranked,reverse=True),1):
    if score<=0:continue
    r=fused.setdefault(i,{**self.data[i],'rrf_score':0,'retrievers':[]});r['rrf_score']+=1/(60+rank);r['retrievers'].append(f'{name} #{rank}')
  return sorted(fused.values(),key=lambda x:x['rrf_score'],reverse=True)[:limit]
def fallback(q,src):
 if not src:return 'I cannot answer that from the policies available to your role. Please contact the compliance team if you need authorized access.'
 ss=re.split(r'(?<=[.!?])\s+',src[0]['text'].replace('\n',' '));terms=set(words(q));return ' '.join(sorted(ss,key=lambda s:len(terms&set(words(s))),reverse=True)[:2])
def answer(q,src):
 key=os.getenv('GROQ_API_KEY')
 if not key or not src:return fallback(q,src),'local grounded fallback'
 evidence='\n\n'.join(f"[{x['id']}] {x['title']}: {x['text']}" for x in src);system='You are a banking-policy assistant. Answer only from the authorized evidence. If insufficient, say so. Be concise and cite source IDs in square brackets.';body={'model':os.getenv('GROQ_MODEL','openai/gpt-oss-20b'),'messages':[{'role':'system','content':system},{'role':'user','content':f'Question: {q}\n\nAuthorized evidence:\n{evidence}'}],'max_completion_tokens':300,'temperature':0.2}
 try:
  r=Request('https://api.groq.com/openai/v1/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':f'Bearer {key}','Content-Type':'application/json'},method='POST')
  with urlopen(r,timeout=30) as response:data=json.loads(response.read())
  text=data.get('choices',[{}])[0].get('message',{}).get('content','');return text.strip() or fallback(q,src),f"Groq ({body['model']})"
 except HTTPError as e:
  try: detail=json.loads(e.read().decode('utf8')).get('error',{}).get('message','')[:160]
  except (ValueError,UnicodeDecodeError): detail='request rejected'
  return fallback(q,src),f'local fallback (Groq HTTP {e.code}: {detail})'
 except (URLError,TimeoutError,ValueError) as e:return fallback(q,src),f'local fallback (Groq {type(e).__name__})'
def audit(q,role,src,mode):
 LOGS.mkdir(parents=True,exist_ok=True); event={'time':datetime.now(timezone.utc).isoformat(),'role':role,'question':q[:500],'source_ids':[x['id'] for x in src],'mode':mode}
 with (LOGS/'queries.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(event)+'\n')
def page():
 opts=''.join(f"<option value='{k}'>{v}</option>" for k,v in ROLES.items());return f"""<!doctype html><title>SecureHybridRAG</title><style>body{{font-family:Arial;background:#f4f7fb;max-width:950px;margin:auto;padding:38px;color:#172033}}form{{display:flex;gap:10px;margin:25px 0}}input,select,button{{padding:13px;border-radius:8px;border:1px solid #b8c6d9;font-size:15px}}input{{flex:1}}button{{background:#1455a3;color:#fff;font-weight:bold}}.card{{background:#fff;padding:19px;border-radius:10px;margin:15px 0;box-shadow:0 2px 8px #dbe3f0}}.source{{border-left:4px solid #27807a}}.muted{{color:#637189;font-size:14px}}</style><h1>SecureHybridRAG</h1><p class='muted'>Role-aware hybrid retrieval for fictional banking-compliance policies</p><form action='/ask'><select name='role'>{opts}</select><input name='q' required placeholder='Ask about KYC, AML, phishing, data access…'><button>Ask</button></form><p class='muted'>BM25 + TF-IDF vector search fused with RRF. Only authorized documents are retrieved.</p>"""
STORE=Hybrid([x for p in sorted(DOCS.glob('*.md')) for x in chunks(p)])
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  parsed=urlparse(self.path)
  if parsed.path=='/':return self.out(page())
  if parsed.path not in {'/ask','/api/ask'}:return self.send_error(404)
  v=parse_qs(parsed.query);q=v.get('q',[''])[0].strip();role=v.get('role',['support'])[0] if v.get('role',['support'])[0] in ROLES else 'support';src=STORE.search(q,role);text,mode=answer(q,src);audit(q,role,src,mode)
  if parsed.path=='/api/ask':return self.jsonout({'question':q,'role':role,'answer':text,'generation_mode':mode,'sources':src})
  cards=''.join(f"<div class='card source'><b>{html.escape(x['title'])}</b> <span class='muted'>[{x['id']}; RRF {x['rrf_score']:.3f}; {', '.join(x['retrievers'])}]</span><p>{html.escape(x['text'])}</p></div>" for x in src) or '<p class=muted>No authorized evidence retrieved.</p>'
  return self.out(page()+f"<div class='card'><h2>Answer</h2><p>{html.escape(text)}</p><p class='muted'>Generation: {html.escape(mode)} | role: {ROLES[role]}</p></div><h2>Authorized retrieved evidence</h2>{cards}")
 def log_message(self,*x):pass
 def out(self,s):self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(s.encode())
 def jsonout(self,x):self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(json.dumps(x).encode())
if __name__=='__main__':
 print(f"SecureHybridRAG: http://127.0.0.1:{os.getenv('RAG_PORT','8000')} ({len(STORE.data)} chunks)");ThreadingHTTPServer(('127.0.0.1',int(os.getenv('RAG_PORT','8000'))),Handler).serve_forever()
