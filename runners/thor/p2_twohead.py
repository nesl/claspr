"""Two-head cost for C (C1: region+speed, C2: lane+speed): both heads as ONE batch on the same image vs two sequential calls (Appendix P prompts via wip fm_loop).
usage: p2_twohead.py <hf model> <tag> [reps=3]. One-letter answers restricted to the option letters, prefix caching on (as the arm server)."""
import sys,os,glob,json,time,numpy as np,torch
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LABEL="Thor JP7, vLLM (TRITON_ATTN, TORCH_SDPA mm encoder), bf16, MAXN, clocks locked"
def main():
    name,tag=sys.argv[1],sys.argv[2]; reps=int(sys.argv[3]) if len(sys.argv)>3 else 3
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING","0")
    from runners import fm_loop
    from transformers import AutoProcessor
    from vllm import LLM,SamplingParams
    kw=dict(min_pixels=28*28*4,max_pixels=800*600); proc=AutoProcessor.from_pretrained(name,**kw)
    llm=LLM(name,max_model_len=4096,gpu_memory_utilization=0.4,kv_cache_memory_bytes=6<<30,max_num_seqs=16,limit_mm_per_prompt={"image":1},dtype="bfloat16",mm_encoder_attn_backend="TORCH_SDPA",attention_backend="TRITON_ATTN",
            enable_prefix_caching=True,mm_processor_cache_gb=0,seed=0,mm_processor_kwargs=kw)
    def bp(t): return proc.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":t}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    imgs=[Image.open(f).convert("RGB") for f in sorted(glob.glob(os.path.expanduser("~/claspr/frames200/frames/*.png")))[:int(os.environ.get("NFRAMES","100000"))]]
    res=dict(model=name,tag=tag,label=LABEL,reps=reps,n_frames=len(imgs),instruction_C1="Follow the white car ahead (synthetic)",pilots={})
    for pilot,instr in (("C1","Follow the white car ahead"),("C2",None)):
        be=fm_loop.VlmBackend(llm,proc.tokenizer,SamplingParams,bp,pilot,instr or fm_loop.C2_INSTRUCTION)
        reqs=lambda im:[{"prompt":bp(t),"multi_modal_data":{"image":im}} for t,_,_ in be.heads]
        samp=[s for _,_,s in be.heads]
        def batch(im): return llm.generate(reqs(im),samp,use_tqdm=False)
        def seq(im):
            rq=reqs(im); return [llm.generate([rq[i]],[samp[i]],use_tqdm=False)[0] for i in range(len(rq))]
        for im in imgs[:5]: batch(im); seq(im)
        out={}
        for mode,fn in (("batch",batch),("sequential",seq)):
            tot=[];ans=[]
            for r in range(reps):
                for im in imgs:
                    t=time.perf_counter(); o=fn(im); tot.append((time.perf_counter()-t)*1e3)
                    if r==0: ans.append([x.outputs[0].token_ids[0] for x in o])
            a=np.array(tot); out[mode]=dict(p50=round(float(np.percentile(a,50)),2),p95=round(float(np.percentile(a,95)),2),p99=round(float(np.percentile(a,99)),2),mean=round(float(a.mean()),2),answers=ans)
        out["same_answers"]=out["batch"]["answers"]==out["sequential"]["answers"]; out["prompts"]=be.prompts
        res["pilots"][pilot]=out; print(pilot,{m:out[m]["p50"] for m in ("batch","sequential")},out["same_answers"],flush=True)
    res["env"]=dict(torch=torch.__version__,vllm=__import__("vllm").__version__,transformers=__import__("transformers").__version__)
    json.dump(res,open(os.path.expanduser(f"~/claspr/results/p2_twohead_{tag}.json"),"w"),indent=1); print("RESULT",tag,flush=True)
if __name__=="__main__": main()
