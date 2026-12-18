"""P2 resolution sweep: one VLM (vLLM, TRITON_ATTN), input widths W, one-token yes/no on frames200 (aspect kept, bicubic resize).
usage: p2_res_sweep.py <hf model> <tag> [reps=3] [widths=320,448,640,896,1280] [frame_dir]
Records per width: total latency p50/p95/p99 (= TTFT, one output token), prompt tokens, visual tokens, yes-probability per frame, agreement with the widest width."""
import sys,os,glob,json,time,math,numpy as np,torch
from PIL import Image
LABEL="Thor JP7, vLLM (TRITON_ATTN, TORCH_SDPA mm encoder), bf16, MAXN, clocks locked"
PROMPT="Is there a car, truck, pedestrian or cyclist anywhere ahead on the road in front of the camera, even far away? Answer with exactly one word: yes or no."
def main():
    name,tag=sys.argv[1],sys.argv[2]; reps=int(sys.argv[3]) if len(sys.argv)>3 else 3
    widths=[int(w) for w in (sys.argv[4] if len(sys.argv)>4 else "320,448,640,896,1280").split(",")]
    fdir=sys.argv[5] if len(sys.argv)>5 else "../frames200/frames"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING","0")
    from transformers import AutoProcessor
    from vllm import LLM,SamplingParams
    kw=dict(min_pixels=28*28*4,max_pixels=1400*1050)   # no downscale below the largest width
    proc=AutoProcessor.from_pretrained(name,**kw)
    llm=LLM(name,max_model_len=6144,gpu_memory_utilization=0.4,kv_cache_memory_bytes=6<<30,max_num_seqs=16,limit_mm_per_prompt={"image":1},dtype="bfloat16",mm_encoder_attn_backend="TORCH_SDPA",attention_backend="TRITON_ATTN",
            enable_prefix_caching=False,mm_processor_cache_gb=0,seed=0,mm_processor_kwargs=kw)
    msgs=[{"role":"user","content":[{"type":"image"},{"type":"text","text":PROMPT}]}]
    text=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    files=sorted(glob.glob(fdir+"/*.png"))[:int(os.environ.get("NFRAMES","100000"))]; raw=[Image.open(f).convert("RGB") for f in files]
    sp=SamplingParams(temperature=0.0,max_tokens=1,logprobs=20)
    img_id=getattr(proc,"image_token_id",None)
    def prep(im,w): return im.resize((w,round(im.height*w/im.width)),Image.BICUBIC)
    def ask(im): return llm.generate([{"prompt":text,"multi_modal_data":{"image":im}}],sp,use_tqdm=False)[0]
    def pyes(o):
        lp=o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        y=sum(math.exp(v.logprob) for v in lp.values() if (v.decoded_token or "").strip().lower()=="yes"); n=sum(math.exp(v.logprob) for v in lp.values() if (v.decoded_token or "").strip().lower()=="no")
        return y/(y+n) if y+n>0 else float("nan")
    res=dict(model=name,tag=tag,label=LABEL,prompt=PROMPT,frames=fdir,n_frames=len(raw),reps=reps,dtype="bfloat16",max_tokens=1,widths={})
    for w in widths:
        ims=[prep(im,w) for im in raw]
        for im in ims[:5]: ask(im)
        tot=[];py=[];ntok=[];nvis=[]
        for r in range(reps):
            for im in ims:
                t=time.perf_counter(); o=ask(im); tot.append((time.perf_counter()-t)*1e3)
                if r==0:
                    py.append(round(pyes(o),4)); ids=o.prompt_token_ids; ntok.append(len(ids)); nvis.append(sum(1 for i in ids if i==img_id) if img_id is not None else None)
        a=np.array(tot)
        res["widths"][str(w)]=dict(size=list(ims[0].size),total_ms=dict(p50=round(float(np.percentile(a,50)),2),p95=round(float(np.percentile(a,95)),2),p99=round(float(np.percentile(a,99)),2),mean=round(float(a.mean()),2)),
            ttft_ms="equals total (one output token)",prompt_tokens=ntok[0],visual_tokens=nvis[0],yes_frac=round(float(np.mean(np.array(py)>0.5)),4),p_yes=py)
        print("W",w,res["widths"][str(w)]["total_ms"],"vis",nvis[0],flush=True)
    ref=np.array(res["widths"][str(max(widths))]["p_yes"])>0.5
    for w in widths: res["widths"][str(w)]["agree_with_widest"]=round(float(np.mean((np.array(res["widths"][str(w)]["p_yes"])>0.5)==ref)),4)
    res["env"]=dict(torch=torch.__version__,vllm=__import__("vllm").__version__,transformers=__import__("transformers").__version__)
    json.dump(res,open(os.path.expanduser(f"~/claspr/results/p2_res_{tag}.json"),"w"),indent=1); print("RESULT",tag,flush=True)
if __name__=="__main__": main()
