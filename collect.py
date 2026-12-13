"""Resumable collector. usage: python3 collect.py grounded|memory [seconds_budget] [run_no]
Keys come from ../keys.txt and are never written to outputs."""
import json,os,sys,time,urllib.request,urllib.error,datetime
from concurrent.futures import ThreadPoolExecutor
os.chdir(os.path.dirname(os.path.abspath(__file__)))
K=dict(l.strip().split('=',1) for l in open('../keys.txt') if '=' in l)
P=json.load(open('data/prompts.json'))
GROQ='https://api.groq.com/openai/v1/chat/completions'
MODELS={'grounded':['openai/gpt-oss-20b','openai/gpt-oss-120b'],
        'memory':['gemini-3.5-flash-lite','openai/gpt-oss-120b']}
def post(url,body,h):
    r=urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json','User-Agent':'Mozilla/5.0',**h})
    return json.load(urllib.request.urlopen(r,timeout=60))
def ask(mode,model,q):
    if model.startswith('gemini'):
        return post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',{'contents':[{'parts':[{'text':q}]}]},{'x-goog-api-key':K['GEMINI_API_KEY'].strip()})
    b={'model':model,'messages':[{'role':'user','content':q}],'reasoning_effort':'low'}
    if mode=='grounded':
        b['messages'].insert(0,{'role':'system','content':'Search the web once, then answer from the results, opening at most one page.'})
        b.update(tools=[{'type':'browser_search'}],tool_choice='required')
    return post(GROQ,b,{'Authorization':'Bearer '+K['GROQ_API_KEY'].strip()})
def run(mode,model,budget,n):
    end=time.time()+budget; done=0
    for p in P:
        f=f"data/raw/{mode}__{model.split('/')[-1]}__r{n}__{p['id']}.json"
        if os.path.exists(f): continue
        if time.time()>end: break
        try: d=ask(mode,model,p['text'])
        except urllib.error.HTTPError as e:
            msg=e.read().decode()[:300]; print(model,p['id'],e.code,msg)
            if e.code==429 and ('per day' in msg or 'TPD' in msg): break
            time.sleep(30); continue
        except Exception as e: print(model,p['id'],repr(e)[:150]); continue
        json.dump({'prompt_id':p['id'],'mode':mode,'model':model,'run':n,'utc':datetime.datetime.utcnow().isoformat(),'response':d},open(f,'w'))
        done+=1; u=d.get('usage',{}).get('total_tokens') or d.get('usageMetadata',{}).get('totalTokenCount')
        print(model,p['id'],'ok',u,flush=True)
        time.sleep(4 if model.startswith('gemini') else (60 if mode=='grounded' else 12))
if __name__=='__main__':
    mode=sys.argv[1]; budget=int(sys.argv[2]) if len(sys.argv)>2 else 100; n=int(sys.argv[3]) if len(sys.argv)>3 else 1
    with ThreadPoolExecutor(2) as ex: list(ex.map(lambda m:run(mode,m,budget,n),MODELS[mode]))
    print('saved',mode,len([x for x in os.listdir('data/raw') if x.startswith(mode)]))
