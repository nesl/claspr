"""Reasoning-latency: Qwen3.5 with thinking ON, max P3_TOKENS (default 2048, env P3_TOKENS) output tokens, then the forced decision letter (B1 prompt, Appendix P), 50 frames of frames200.
usage: p2_reason.py <hf model> <tag> [nframes=50] [--resume]: each frame's row is appended to ~/claspr/results/p2_reason_<tag>.rows.jsonl as it finishes; --resume skips the frames already there. TTFT = separate max_tokens=1 call on the same prompt; decode tok/s = (n_out-1)/(gen_total-TTFT)."""
import sys,os,glob,json,time,numpy as np,torch
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LABEL="Thor JP7, vLLM (TRITON_ATTN, TORCH_SDPA mm encoder), bf16, MAXN, clocks locked"
def main():
    args=[x for x in sys.argv[1:] if x!="--resume"]; resume="--resume" in sys.argv
    name,tag=args[0],args[1]; nf=int(args[2]) if len(args)>2 else 50
    rows_path=os.path.expanduser(f"~/claspr/results/p2_reason_{tag}.rows.jsonl")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING","0")
    from runners import fm_loop, truncation
    from runners import resume as resume_files
    if resume_files.refuse_overwrite(rows_path,resume): raise SystemExit(resume_files.refuse_overwrite(rows_path,resume))
    done={r["i"]:r for r in resume_files.load_rows(rows_path)} if resume else {}; append=resume_files.Appender(rows_path)
    P3=int(os.environ.get("P3_TOKENS",truncation.P3_TOKENS))
    from transformers import AutoProcessor
    from vllm import LLM,SamplingParams
    kw=dict(min_pixels=28*28*4,max_pixels=800*600); proc=AutoProcessor.from_pretrained(name,**kw)
    llm=LLM(name,max_model_len=4096,gpu_memory_utilization=0.4,kv_cache_memory_bytes=6<<30,max_num_seqs=16,limit_mm_per_prompt={"image":1},dtype="bfloat16",mm_encoder_attn_backend="TORCH_SDPA",attention_backend="TRITON_ATTN",
            enable_prefix_caching=True,mm_processor_cache_gb=0,seed=0,mm_processor_kwargs=kw)
    text,labels=fm_loop.prompt_texts("B1")["drive"]
    def bp(**k): return proc.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":text}]}],tokenize=False,add_generation_prompt=True,**k)
    P_on=bp(enable_thinking=True); print("RENDERED_TAIL",repr(P_on[-40:]),flush=True)
    ids=[proc.tokenizer.encode(l,add_special_tokens=False)[0] for l in fm_loop.LETTERS[:len(labels)]]
    imgs=[Image.open(f).convert("RGB") for f in sorted(glob.glob(os.path.expanduser("~/claspr/frames200/frames/*.png")))[:nf]]
    sp_gen=SamplingParams(temperature=0.0,max_tokens=P3); sp1=SamplingParams(temperature=0.0,max_tokens=1)
    sp_f=SamplingParams(temperature=0.0,max_tokens=1,allowed_token_ids=ids)
    g=lambda p,im,sp:llm.generate([{"prompt":p,"multi_modal_data":{"image":im}}],sp,use_tqdm=False)[0]
    for im in imgs[:3]: g(P_on,im,sp_gen)
    R=[]
    for i,im in enumerate(imgs):
        if i in done: R.append(done[i]); continue
        t=time.perf_counter(); g(P_on,im,sp1); ttft=(time.perf_counter()-t)*1e3
        t=time.perf_counter(); o=g(P_on,im,sp_gen); gen=(time.perf_counter()-t)*1e3; n=len(o.outputs[0].token_ids); txt=o.outputs[0].text; cut=o.outputs[0].finish_reason=="length"
        closed="</think>" in txt; cont=P_on+(txt.split("</think>")[0] if closed else txt)+"\n</think>\n\n"
        t=time.perf_counter(); f=g(cont,im,sp_f); fin=(time.perf_counter()-t)*1e3
        R.append(dict(ttft=ttft,gen=gen,n=n,tps=(n-1)/max((gen-ttft)/1e3,1e-6) if n>1 else None,forced=fin,total=gen+fin,closed=closed,truncated=cut,letter=labels[ids.index(f.outputs[0].token_ids[0])]))
        R[-1]["i"]=i; append([R[-1]])
    s=lambda k:{q:round(float(np.percentile([r[k] for r in R if r[k] is not None],p)),2) for q,p in (("p50",50),("p95",95))}
    res=dict(model=name,tag=tag,label=LABEL,prompt=text,thinking="ON (default template), max %d output tokens, then '</think>' forced and one allowed-letter token"%P3,n_frames=len(R),ttft_ms=s("ttft"),gen_ms=s("gen"),forced_ms=s("forced"),total_ms=s("total"),
        output_tokens=s("n"),decode_tok_per_s=s("tps"),think_closed_frac=round(float(np.mean([r["closed"] for r in R])),3),truncated_frac=round(float(np.mean([r["truncated"] for r in R])),3),max_new_tokens=P3,letters={l:sum(r["letter"]==l for r in R) for l in labels},per_frame=R,
        env=dict(torch=torch.__version__,vllm=__import__("vllm").__version__,transformers=__import__("transformers").__version__))
    json.dump(res,open(os.path.expanduser(f"~/claspr/results/p2_reason_{tag}.json"),"w"),indent=1); print("RESULT",tag,res["total_ms"],res["decode_tok_per_s"],flush=True)
    bad=truncation.truncation_failure([r["truncated"] for r in R],"p2_reason %s"%tag)
    if bad: print(bad,file=sys.stderr,flush=True); raise SystemExit(3)
if __name__=="__main__": main()
