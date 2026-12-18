"""Multi-frame cost: K=1,2,4 images at width 640, B1 prompt, forced letter, thinking off, 50 prompts (consecutive frames of frames200). Prefill ms = total latency of the one-token call.
usage: p2_multiframe.py <hf model> <tag> [nprompts=50]"""
import sys,os,glob,json,time,numpy as np,torch
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LABEL="Thor JP7, vLLM (TRITON_ATTN, TORCH_SDPA mm encoder), bf16, MAXN, clocks locked"
def main():
    name,tag=sys.argv[1],sys.argv[2]; npr=int(sys.argv[3]) if len(sys.argv)>3 else 50
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING","0")
    from runners import fm_loop
    from transformers import AutoProcessor
    from vllm import LLM,SamplingParams
    kw=dict(min_pixels=28*28*4,max_pixels=1400*1050); proc=AutoProcessor.from_pretrained(name,**kw)
    llm=LLM(name,max_model_len=6144,gpu_memory_utilization=0.4,kv_cache_memory_bytes=6<<30,max_num_seqs=16,limit_mm_per_prompt={"image":4},dtype="bfloat16",mm_encoder_attn_backend="TORCH_SDPA",attention_backend="TRITON_ATTN",
            enable_prefix_caching=False,mm_processor_cache_gb=0,seed=0,mm_processor_kwargs=kw)
    text,labels=fm_loop.prompt_texts("B1")["drive"]
    ids=[proc.tokenizer.encode(l,add_special_tokens=False)[0] for l in fm_loop.LETTERS[:len(labels)]]
    sp=SamplingParams(temperature=0.0,max_tokens=1,allowed_token_ids=ids)
    files=sorted(glob.glob(os.path.expanduser("~/claspr/frames200/frames/*.png")))
    raw=[Image.open(f).convert("RGB") for f in files[:npr+4]]; W=640
    ims=[im.resize((W,round(im.height*W/im.width)),Image.BICUBIC) for im in raw]
    img_id=getattr(proc,"image_token_id",None); res=dict(model=name,tag=tag,label=LABEL,width=W,n_prompts=npr,thinking="off",prompt=text,K={})
    for K in (1,2,4):
        msg=[{"role":"user","content":[{"type":"image"}]*K+[{"type":"text","text":text}]}]
        p=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        run=lambda i:llm.generate([{"prompt":p,"multi_modal_data":{"image":ims[i:i+K]}}],sp,use_tqdm=False)[0]
        for i in range(3): run(i)
        tot=[];nv=None;nt=None;L=[]
        for i in range(npr):
            t=time.perf_counter(); o=run(i); tot.append((time.perf_counter()-t)*1e3)
            if i==0: nt=len(o.prompt_token_ids); nv=sum(1 for x in o.prompt_token_ids if x==img_id) if img_id is not None else None
            L.append(labels[ids.index(o.outputs[0].token_ids[0])])
        a=np.array(tot); res["K"][str(K)]=dict(prefill_ms=dict(p50=round(float(np.percentile(a,50)),2),p95=round(float(np.percentile(a,95)),2),p99=round(float(np.percentile(a,99)),2)),prompt_tokens=nt,visual_tokens=nv,letters={l:L.count(l) for l in labels})
        print("K",K,res["K"][str(K)]["prefill_ms"],nv,flush=True)
    res["env"]=dict(torch=torch.__version__,vllm=__import__("vllm").__version__,transformers=__import__("transformers").__version__)
    json.dump(res,open(os.path.expanduser(f"~/claspr/results/p2_multiframe_{tag}.json"),"w"),indent=1); print("RESULT",tag,flush=True)
if __name__=="__main__": main()
