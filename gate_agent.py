import argparse,json,os,re,time
from pathlib import Path
from urllib.parse import urlparse
import fitz,ollama,requests
from bs4 import BeautifulSoup
try:
 from ddgs import DDGS
except ImportError: DDGS=None
MODEL=os.getenv('OLLAMA_MODEL','llama3.2'); TAVILY=os.getenv('TAVILY_API_KEY',''); OUT=Path('gate_research_output'); OUT.mkdir(exist_ok=True)
HEAD={'User-Agent':'Mozilla/5.0'}

def ask(prompt,json_mode=True):
 r=ollama.chat(model=MODEL,messages=[{'role':'system','content':'You are a careful GATE CSE research assistant. Never invent PYQ years, questions, URLs, or evidence.'},{'role':'user','content':prompt}],options={'temperature':0.1})
 s=r['message']['content'].strip(); s=re.sub(r'^```(?:json)?\s*|\s*```$','',s).strip()
 return json.loads(s) if json_mode else s

def pdf_text(p):
 with fitz.open(p) as d: return '\n'.join(f'--- PAGE {i+1} ---\n{x.get_text()}' for i,x in enumerate(d) if x.get_text().strip())

def search(q,n=5):
 try:
  if TAVILY:
   r=requests.post('https://api.tavily.com/search',json={'api_key':TAVILY,'query':q,'search_depth':'advanced','max_results':n},timeout=30); r.raise_for_status()
   return [{'title':x.get('title',''),'url':x.get('url',''),'snippet':x.get('content','')[:1500]} for x in r.json().get('results',[])]
  if DDGS is None: raise RuntimeError('Install ddgs: pip install ddgs')
  with DDGS() as d: return [{'title':x.get('title',''),'url':x.get('href',''),'snippet':x.get('body','')[:1500]} for x in d.text(q,max_results=n)]
 except Exception as e:
  print(' search warning:',e); return []

def page(url):
 try:
  if urlparse(url).scheme not in ('http','https'): return ''
  r=requests.get(url,headers=HEAD,timeout=12); r.raise_for_status()
  if 'text/html' not in r.headers.get('content-type',''): return ''
  s=BeautifulSoup(r.text,'html.parser')
  for t in s(['script','style','noscript','svg','nav','footer']): t.decompose()
  return re.sub(r'\s+',' ',s.get_text(' ',strip=True))[:5000]
 except Exception:return ''

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('pdf'); ap.add_argument('--max-topics',type=int,default=25); a=ap.parse_args()
 print('📄 Reading PDF...'); txt=pdf_text(a.pdf)
 if not txt.strip(): raise SystemExit('No selectable text. OCR the PDF first.')
 print('🤖 Analyzing syllabus with Ollama...')
 syllabus=ask(f'''Extract EVERY meaningful section, topic and subtopic actually present in this GATE syllabus. Preserve its terminology and hierarchy. Do not add general knowledge. Return JSON {{"sections":[{{"section":"...","topics":[{{"topic":"...","subtopics":["..."]}}]}}]}}\nSOURCE:\n{txt[:60000]}''')
 topics=[x['topic'] for s in syllabus.get('sections',[]) for x in s.get('topics',[]) if x.get('topic')][:a.max_topics]
 reports=[]
 for i,t in enumerate(topics,1):
  print(f'🔎 [{i}/{len(topics)}] {t}')
  rs=[]; seen=set()
  for q in [f'GATE CSE "{t}" previous year questions solutions',f'GATE CSE "{t}" PYQ answer',f'GATE CSE "{t}" notes tutorial']:
   for x in search(q):
    if x['url'] and x['url'] not in seen: seen.add(x['url']); rs.append(x)
   time.sleep(.3)
  ev=[{**x,'page':page(x['url'])} for x in rs[:12]]
  reports.append(ask(f'''Analyze topic: {t}\nWEB EVIDENCE:\n{json.dumps(ev,ensure_ascii=False)}\nReturn JSON {{"topic":{json.dumps(t)},"importance":"high|medium|low|uncertain","reason":"evidence-based reason","pyq_themes":[{{"theme":"verified recurring theme","years_found":[],"evidence_urls":[]}}],"questions":[{{"year":"","short_paraphrase":"","answer_or_method":"","small_explanation":"","source_url":""}}],"study_points":[],"resources":[{{"title":"","url":"","why_useful":""}}]}}. Never invent a year/question. Use short paraphrases only; if evidence is insufficient, say so.'''))
  time.sleep(.2)
 synthesis=ask(f'''Create a neutral GATE study plan from this syllabus and research. Return JSON {{"important_topics":[{{"topic":"","reason":""}}],"common_pyq_patterns":[],"study_order":[{{"stage":1,"topics":[],"reason":""}}],"warnings":[]}}. Do not invent evidence.\nSYLLABUS:{json.dumps(syllabus)}\nRESEARCH:{json.dumps(reports)}''')
 data={'source_pdf':str(Path(a.pdf).resolve()),'syllabus':syllabus,'reports':reports,'synthesis':synthesis}
 (OUT/'research_data.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf8')
 md=['# GATE CSE Syllabus Research Report','',f'**Source:** `{Path(a.pdf).name}`','', '## Syllabus coverage']
 for s in syllabus.get('sections',[]):
  md += [f"### {s.get('section','')}" ] + [f"- **{x.get('topic','')}**: {', '.join(x.get('subtopics',[]))}" for x in s.get('topics',[])]
 md += ['', '## Important topics']+[f"- **{x.get('topic','')}** — {x.get('reason','')}" for x in synthesis.get('important_topics',[])]
 md += ['', '## Topic research']
 for r in reports:
  md += [f"### {r.get('topic','')}",f"**Importance:** {r.get('importance','uncertain')}",f"**Reason:** {r.get('reason','')}",'','**PYQ themes**']
  themes=r.get('pyq_themes',[])
  md += [f"- {x.get('theme','')} — years: {', '.join(map(str,x.get('years_found',[]))) or 'not verified'} — evidence: {', '.join(x.get('evidence_urls',[]))}" for x in themes] or ['- No repeated-PYQ claim sufficiently verified.']
  if r.get('questions'): md += ['','**Question examples / concise solutions**']+[f"- **{x.get('year','unknown')}** {x.get('short_paraphrase','')}\n  - Method/answer: {x.get('answer_or_method','')}\n  - Explanation: {x.get('small_explanation','')}\n  - Source: {x.get('source_url','')}" for x in r['questions']]
  md += ['','**Study points**']+[f"- {x}" for x in r.get('study_points',[])]+['','**Resources**']+[f"- [{x.get('title','Resource')}]({x.get('url','')}) — {x.get('why_useful','')}" for x in r.get('resources',[])]
 md += ['', '## Study order']
 for x in synthesis.get('study_order',[]): md += [f"### Stage {x.get('stage','')}",x.get('reason','')]+[f"- {t}" for t in x.get('topics',[])]
 md += ['', '## Warnings']+[f"- {x}" for x in synthesis.get('warnings',[])]
 (OUT/'GATE_research_report.md').write_text('\n'.join(md),encoding='utf8')
 print('\n✅ Done. Open gate_research_output/GATE_research_report.md')

if __name__=='__main__': main()
