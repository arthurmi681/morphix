"""MORPHIX - text / photo / video -> short AI video, on Kaggle GPUs (2x T4).

PROTOTYPE. Research code, not production software. See README.md for limits.

Pipeline: ComfyUI (Wan 2.2 GGUF + LoRA, Wan 2.1 VACE for video editing) runs
one instance per GPU; long clips are split into 81-frame segments with an
8-frame overlap, generated in parallel, then stitched by a small Rust tool
(costura) and encoded with ffmpeg. Served through FastAPI behind a login.

Configuration: secrets come from Kaggle Secrets (MORPHIX_USERNAME,
MORPHIX_PASSWORD, NGROK_AUTHTOKEN) or from environment variables of the same
name when running outside Kaggle.
"""
import os
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web")
PAGE = open(os.path.join(WEB, "index.html"), encoding="utf-8").read()
LOGIN = open(os.path.join(WEB, "login.html"), encoding="utf-8").read()

def secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ[name]

import os, subprocess, shutil
ROOT='/kaggle/temp'; COMFY=ROOT+'/ComfyUI'; os.makedirs(ROOT,exist_ok=True)
def sh(c): subprocess.run(c,shell=True,check=True)
if not os.path.exists(COMFY):
    sh(f'git clone --depth 1 https://github.com/comfyanonymous/ComfyUI {COMFY}')
    sh(f'git clone --depth 1 https://github.com/city96/ComfyUI-GGUF {COMFY}/custom_nodes/ComfyUI-GGUF')
sh(f'pip install -q -r {COMFY}/requirements.txt gguf pyngrok fastapi uvicorn python-multipart huggingface_hub')
print('Free disk space (GB):', shutil.disk_usage(ROOT).free//10**9)
open(ROOT+'/costura.rs','w').write(r"""use std::{env,fs::File,io::*};
fn main(){let a:Vec<String>=env::args().collect();let n=|i:usize|a[i].parse::<usize>().unwrap();
let(f,ov,total)=(n(1)*n(2)*3,n(3),n(4));let files=&a[5..];
let mut out=BufWriter::new(stdout().lock());let mut tail:Vec<Vec<u8>>=vec![];let mut done=0;
for(i,p) in files.iter().enumerate(){let len=File::open(p).unwrap().metadata().unwrap().len() as usize/f;
let mut r=BufReader::new(File::open(p).unwrap());let mut next=vec![];
for k in 0..len{let mut b=vec![0u8;f];r.read_exact(&mut b).unwrap();
if i>0&&k<ov{let w=((k+1)*256/(ov+1)) as u32;for(x,y) in b.iter_mut().zip(&tail[k]){*x=((*x as u32*w+*y as u32*(256-w))>>8) as u8;}}
if i+1<files.len()&&k+ov>=len{next.push(b);}else if done<total{out.write_all(&b).unwrap();done+=1;}}
tail=next;}}""")
if not os.path.exists(os.path.expanduser('~/.cargo/bin/rustc')):
    sh('curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal')
sh(f'~/.cargo/bin/rustc -C opt-level=3 -C target-cpu=native {ROOT}/costura.rs -o {ROOT}/costura')

# %%
from huggingface_hub import hf_hub_download, list_repo_files
R22='Comfy-Org/Wan_2.2_ComfyUI_Repackaged'; R21='Comfy-Org/Wan_2.1_ComfyUI_repackaged'
def get(repo,path,folder):
    dst=f'{COMFY}/models/{folder}/{os.path.basename(path)}'
    if not os.path.exists(dst):
        src=hf_hub_download(repo,path,local_dir=ROOT+'/dl'); shutil.move(src,dst)
    return os.path.basename(path)
def find(repo,*words):
    r=sorted(f for f in list_repo_files(repo) if all(w in f.lower() for w in words))
    if not r: raise RuntimeError(f'Arquivo not found em {repo}: {words}')
    return r[-1]
CACHE={}
def modelos(tipo):  # downloads only when needed: 't2v' ou 'i2v'
    if tipo not in CACHE:
        repo=f'QuantStack/Wan2.2-{tipo.upper()}-A14B-GGUF'; m={}
        for n in ('high','low'):
            m[n]=get(repo,find(repo,n,'q4_k_m.gguf'),'unet')
            m['lora_'+n]=get(R22,find(R22,'loras/',f'wan2.2_{tipo}',  'lightx2v',f'{n}_noise'),'loras')
        CACHE[tipo]=m
    return CACHE[tipo]
TE=get(R21,'split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors','text_encoders')
VAE=get(R21,'split_files/vae/wan_2.1_vae.safetensors','vae')
os.makedirs(COMFY+'/models/upscale_models',exist_ok=True)
UP=COMFY+'/models/upscale_models/x2.pth'
if not os.path.exists(UP): sh(f'wget -q -O {UP} https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth')
import threading
LOCK=threading.Lock()
def vace():
    if 'vace' not in CACHE:
        r='QuantStack/Wan2.1_14B_VACE-GGUF'; k='Kijai/WanVideo_comfy'
        CACHE['vace']={'u':get(r,find(r,'q4_k_m.gguf'),'unet'),'l':get(k,find(k,'lightx2v_t2v_14b','rank64_'),'loras')}
    return CACHE['vace']

# %%
import time, requests, json, random, glob, queue
PARALELO=2  # if you run out of RAM, set to 1
GPUS=queue.Queue()
for i in range(PARALELO):
    port=8188+i; log=open(f'{ROOT}/comfy{i}.log','w')
    subprocess.Popen(['python','main.py','--port',str(port),'--cache-none'],cwd=COMFY,stdout=log,stderr=log,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(i)})
    for _ in range(180):
        try: requests.get(f'http://127.0.0.1:{port}/system_stats',timeout=2); break
        except Exception: time.sleep(2)
    else: raise RuntimeError(f'GPU {i} did not start. See comfy{i}.log')
    GPUS.put(port)

# %%
def fluxo(modo,prompt,w,h,seed,prefix,arquivos,forca):
    g={}
    def node(k,cls,**i): g[k]={'class_type':cls,'inputs':i}; return [k,0]
    with LOCK: m=vace() if modo=='ref' else modelos('i2v' if modo=='foto' else 't2v')
    clip=node('clip','CLIPLoader',clip_name=TE,type='wan')
    pos=node('pos','CLIPTextEncode',clip=clip,text=prompt)
    neg=node('neg','CLIPTextEncode',clip=clip,text='blurry, low quality, distorted, deformed, watermark')
    vae=node('vae','VAELoader',vae_name=VAE)
    def model(n):
        u=node('u'+n,'UnetLoaderGGUF',unet_name=m[n])
        l=node('l'+n,'LoraLoaderModelOnly',model=u,lora_name=m['lora_'+n],strength_model=1.0)
        return node('s'+n,'ModelSamplingSD3',model=l,shift=5.0)
    def amostra(k,mod,lat,p,n,steps,ini,fim,ruido,sobra):
        return node(k,'KSamplerAdvanced',model=mod,add_noise=ruido,noise_seed=seed,steps=steps,cfg=1.0,
            sampler_name='euler',scheduler='simple',positive=p,negative=n,latent_image=lat,
            start_at_step=ini,end_at_step=fim,return_with_leftover_noise=sobra)
    size=dict(width=w,height=h,length=81,batch_size=1)
    if modo=='ref':  # video + reference photo (VACE)
        v=node('v','LoadVideo',file=arquivos[0]); node('c','GetVideoComponents',video=v)
        u=node('u','UnetLoaderGGUF',unet_name=m['u'])
        l=node('l','LoraLoaderModelOnly',model=u,lora_name=m['l'],strength_model=1.0)
        sm=node('s','ModelSamplingSD3',model=l,shift=5.0)
        node('w','WanVaceToVideo',positive=pos,negative=neg,vae=vae,strength=1.0,control_video=['c',0],
            reference_image=node('i','LoadImage',image=arquivos[1]),**size)
        k=amostra('k',sm,['w',2],['w',0],['w',1],4,0,4,'enable','disable')
        out=node('t','TrimVideoLatent',samples=k,trim_amount=['w',3])
    elif modo=='video':  # redo only the last steps: keeps motion and composition
        v=node('v','LoadVideo',file=arquivos[0]); node('c','GetVideoComponents',video=v)
        lat=node('enc','VAEEncode',pixels=['c',0],vae=vae)
        out=amostra('k',model('low'),lat,pos,neg,8,8-forca,8,'enable','disable')
    else:
        p,n=pos,neg
        if modo=='foto':
            extra={'start_image':node('i0','LoadImage',image=arquivos[0])}
            cls='WanImageToVideo'
            if len(arquivos)>1:
                extra['end_image']=node('i1','LoadImage',image=arquivos[1]); cls='WanFirstLastFrameToVideo'
            node('w',cls,positive=pos,negative=neg,vae=vae,**size,**extra)
            p,n,lat=['w',0],['w',1],['w',2]
        else: lat=node('e','EmptyHunyuanLatentVideo',**size)
        a=amostra('k1',model('high'),lat,p,n,4,0,2,'enable','enable')
        out=amostra('k',model('low'),a,p,n,4,2,4,'disable','disable')
    img=node('d','VAEDecode',samples=out,vae=vae)
    um=node('um','UpscaleModelLoader',model_name='x2.pth')
    big=node('up','ImageUpscaleWithModel',upscale_model=um,image=img)
    node('save','SaveImage',images=big,filename_prefix=prefix)
    return g

def gerar(prefix,*args):  # roda um trecho na primeira GPU idle
    port=GPUS.get(); api=f'http://127.0.0.1:{port}'
    try:
        r=requests.post(api+'/prompt',json={'prompt':fluxo(args[0],args[1],args[2],args[3],args[4],prefix,args[5],args[6])})
        if not r.ok: raise RuntimeError(r.text[:600])
        pid=r.json()['prompt_id']
        while True:
            h=requests.get(f'{api}/history/{pid}').json().get(pid)
            if h:
                if h['status']['status_str']=='error': raise RuntimeError(f'Falha na GPU {port-8188}. Veja comfy{port-8188}.log')
                break
            time.sleep(2)
    finally: GPUS.put(port)
    pngs=sorted(glob.glob(f'{COMFY}/output/{prefix}_*.png')); last=prefix+'.png'
    shutil.copy(pngs[-1],f'{COMFY}/input/{last}')
    raw=f'{ROOT}/{prefix}.raw'
    sh(f'ffmpeg -y -loglevel error -framerate 16 -i {COMFY}/output/{prefix}_%05d_.png -f rawvideo -pix_fmt rgb24 {raw}')
    size=Image.open(pngs[0]).size
    for f in pngs: os.remove(f)
    return raw,size,last
from PIL import Image
OUT='/kaggle/working/videos'; os.makedirs(OUT,exist_ok=True)


# ---------- server ----------
import uuid, secrets, uvicorn, cv2, base64, math
from concurrent.futures import ThreadPoolExecutor
from typing import List
from fastapi import FastAPI, Form, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, Response, RedirectResponse
USER=secret('MORPHIX_USERNAME'); SENHA=secret('MORPHIX_PASSWORD')
app=FastAPI(); JOBS={}; SESS=set(); jobs=ThreadPoolExecutor(3); trechos=ThreadPoolExecutor(PARALELO)
@app.middleware('http')
async def trava(req:Request,nxt):
    if req.url.path in ('/login','/bg.jpg') or req.cookies.get('m') in SESS: return await nxt(req)
    if req.url.path=='/': return HTMLResponse(LOGIN.replace('__ERRO__',''))
    return Response(status_code=401)
@app.post('/login')
def login(u:str=Form(),s:str=Form()):
    if not (secrets.compare_digest(u.encode(),USER.encode()) & secrets.compare_digest(s.encode(),SENHA.encode())):
        time.sleep(1); return HTMLResponse(LOGIN.replace('__ERRO__','Incorrect username or password'),401)
    t=secrets.token_urlsafe(32); SESS.add(t); r=RedirectResponse('/',303)
    r.set_cookie('m',t,httponly=True,samesite='lax',secure=True); return r
@app.get('/bg.jpg')
def bg(): return FileResponse(os.path.join(WEB,'bg.jpg'),media_type='image/jpeg')
@app.get('/',response_class=HTMLResponse)
def home(): return HTMLResponse(PAGE)

def juntar(job,partes,ov,total,final,audio=None):
    w,h=partes[0][1]; W,H=final; raws=' '.join(p[0] for p in partes)
    a=f'-i "{audio}" -map 0:v -map 1:a? -c:a aac -shortest' if audio else ''
    subprocess.run(executable='/bin/bash',shell=True,check=True,args=f'set -o pipefail; {ROOT}/costura {w} {h} {ov} {total} {raws} | ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {w}x{h} -r 16 -i - {a} '
       f'-vf "scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}" -c:v libx264 -crf 17 -pix_fmt yuv420p {OUT}/{job}.mp4')
    for p in partes: os.remove(p[0])

def melhorar(job,prompt,src,ref,seed,forca):
    cap=cv2.VideoCapture(src); W,H=int(cap.get(3))//2*2,int(cap.get(4))//2*2; cap.release()
    w=round(math.sqrt(832*480*W/H)/16)*16; h=round(math.sqrt(832*480*H/W)/16)*16
    base=f'{ROOT}/{job}_base.mp4'
    sh(f'ffmpeg -y -loglevel error -i "{src}" -vf "scale={w}:{h},fps=16" -an -crf 12 {base}')
    total=int(cv2.VideoCapture(base).get(cv2.CAP_PROP_FRAME_COUNT)); ov=8; step=81-ov
    fs=[]
    for i in range(1+max(0,math.ceil((total-81)/step))):
        n=f'{job}_in{i}.mp4'; s=i*step
        sh(f'ffmpeg -y -loglevel error -i {base} -vf "trim=start_frame={s}:end_frame={s+81},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop=81" -frames:v 81 -crf 12 {COMFY}/input/{n}')
        fs.append(trechos.submit(gerar,f'{job}_{i}','ref' if ref else 'video',prompt,w,h,seed,[n,ref],forca))
    juntar(job,[f.result() for f in fs],ov,total,(W,H),src)

def criar(job,prompt,fotos,ratio,dur,seed):
    w,h,W,H={'16:9':(832,480,1920,1080),'9:16':(480,832,1080,1920),'1:1':(624,624,1080,1080)}[ratio]
    partes=[]; ultimo=None
    for i in range(dur):
        inicio=ultimo or (fotos[0] if fotos else None)
        arq=[inicio] if inicio else []
        if inicio and len(fotos)>1 and i==dur-1: arq.append(fotos[1])
        p=trechos.submit(gerar,f'{job}_{i}','foto' if arq else 'texto',prompt,w,h,seed+i,arq,2).result()
        partes.append(p); ultimo=p[2]
    juntar(job,partes,1,81*dur-(dur-1),(W,H))

def rodar(job,f,*a):
    try: f(job,*a); JOBS[job]='ok'
    except Exception as e: JOBS[job]=str(e)

@app.post('/api/gerar')
def api(prompt:str=Form(''),ratio:str=Form('16:9'),n:int=Form(1),forca:int=Form(2),dur:int=Form(1),base:str=Form(''),files:List[UploadFile]=File([])):
    fotos=[]; videos=[]
    for f in files:
        nome=uuid.uuid4().hex+os.path.splitext(f.filename)[1].lower(); p=f'{COMFY}/input/{nome}'
        with open(p,'wb') as o: shutil.copyfileobj(f.file,o)
        if f.content_type.startswith('video'): videos.append(p)
        else: fotos.append(nome)
    if base in JOBS and not videos: videos=[f'{OUT}/{base}.mp4']
    if not (videos or fotos or prompt.strip()): raise HTTPException(400,'Write a prompt or upload a file')
    prompt=prompt.strip() or 'realistic, highly detailed, natural lighting, sharp focus'
    ids=[]
    for _ in range(max(1,min(n,3))):
        job=uuid.uuid4().hex[:10]; JOBS[job]='fila'; ids.append(job); seed=random.randrange(2**50)
        if videos: jobs.submit(rodar,job,melhorar,prompt,videos[0],fotos[0] if fotos else None,seed,max(2,min(forca,4)))
        else: jobs.submit(rodar,job,criar,prompt,fotos[:2],ratio,max(1,min(dur,3)),seed)
    return {'ids':ids}
@app.get('/api/job/{j}')
def status(j:str): return {'status':JOBS.get(j,'not found')}
@app.get('/videos/{j}.mp4')
def video(j:str):
    if JOBS.get(j)!='ok': raise HTTPException(404)
    return FileResponse(f'{OUT}/{j}.mp4',media_type='video/mp4')
from pyngrok import ngrok
import threading
threading.Thread(target=uvicorn.run,args=(app,),kwargs={'port':8000,'log_level':'warning'},daemon=True).start()
ngrok.set_auth_token(secret('NGROK_AUTHTOKEN'))
print('MORPHIX:', ngrok.connect(8000).public_url, '(log in with MORPHIX_USERNAME and MORPHIX_PASSWORD)')
