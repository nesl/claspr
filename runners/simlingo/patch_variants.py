"""Variant patches for the local SimLingo clone (never committed to that repo). Idempotent.
Run-time switches (environment variables, read by the patched code):
  SL_LANG=0   skip the text decode (zero generated tokens); the driving queries follow the prompt directly.
              (The repo's own predict_language=False branch is broken at inference: TypeError in split_outputs_by_adaptor.)
  SL_COT=0    prompt 'Predict the waypoints.' instead of 'What should the ego do next?' (use_cot=False)
  SL_KV=1     KV-cached greedy text decode (baseline re-runs the full sequence per token)
  SL_ASYNC=1  deployment mode: world paced at 20 Hz wall clock, model runs in a worker thread
              (latest-only), vehicle applies the last finished control (stale plan) until a new one arrives.
Always: per-step stage timers printed as CLASPR_TIMING lines.
Usage: python patch_variants.py <simlingo_repo_dir>"""
import sys, pathlib
R = pathlib.Path(sys.argv[1])

def edit(path, pairs):
    p = R / path
    s = p.read_text()
    if "CLASPR_V" in s:
        return
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:60], s.count(old))
        s = s.replace(old, new)
    p.write_text("# CLASPR_V\n" + s)

# ---- llm.py: cached decode + first-token timer
edit("simlingo_training/models/language_model/llm.py", [
("    def greedy_sample(\n", '''    def _greedy_sample_cached(self, input_embeds, max_new_tokens=100, eos_token_id=None,
                              input_embed_matrix=None, logit_matrix=None, attention_mask=None):
        import time
        B = input_embeds.size(0)
        assert B == 1
        sampled = torch.empty((B, max_new_tokens), device=input_embeds.device, dtype=torch.long)
        if eos_token_id is not None:
            sampled.fill_(eos_token_id)
        cur, full, mask, past = input_embeds, input_embeds, attention_mask, None
        for i in range(max_new_tokens):
            out = self.model(inputs_embeds=cur, attention_mask=mask, past_key_values=past,
                             use_cache=True, output_hidden_states=True, return_dict=True)
            past = out.past_key_values
            nxt = F.linear(out.hidden_states[-1][:, -1], logit_matrix).argmax(dim=-1)
            x = F.embedding(nxt.unsqueeze(1), input_embed_matrix)
            full = torch.cat([full, x], dim=1)
            mask = torch.cat([mask, torch.ones((B, 1), device=mask.device)], dim=1)
            sampled[:, i] = nxt
            cur = x
            if i == 0:
                torch.cuda.synchronize(); self._t_first = time.perf_counter()
            if eos_token_id is not None and (nxt == eos_token_id).all():
                sampled = sampled[:, : i + 1]
                break
        return sampled, full

    def greedy_sample(
'''),
("        if input_embed_matrix is None:\n            if self.embed_tokens is None:",
 "        import os\n        if os.environ.get('SL_LANG') == '0':\n            import time; torch.cuda.synchronize(); self._t_first = time.perf_counter()\n            return torch.empty((input_embeds.size(0), 0), dtype=torch.long, device=input_embeds.device), input_embeds\n        if os.environ.get('SL_KV') == '1':\n            return self._greedy_sample_cached(input_embeds, max_new_tokens, eos_token_id, input_embed_matrix, logit_matrix, attention_mask)\n        if input_embed_matrix is None:\n            if self.embed_tokens is None:"),
("            sampled_tokens[incomplete_seq_mask, i] = next_token[incomplete_seq_mask]\n",
 "            sampled_tokens[incomplete_seq_mask, i] = next_token[incomplete_seq_mask]\n            if i == 0:\n                import time; torch.cuda.synchronize(); self._t_first = time.perf_counter()\n"),
])

# ---- driving.py: stage timers
edit("simlingo_training/models/driving.py", [
("        self.speed_wps, self.route, self.language = None, None, []\n        try:",
 "        import time, os\n        torch.cuda.synchronize(); _s0 = time.perf_counter()\n        self.speed_wps, self.route, self.language = None, None, []\n        try:"),
("                # BUG: input_embeds, cot\n",
 "                torch.cuda.synchronize(); _s1 = time.perf_counter()\n                # BUG: input_embeds, cot\n"),
("                inputs_driving = self.adaptors.driving(driving_input)\n",
 "                torch.cuda.synchronize(); _s2 = time.perf_counter()\n                _s_first = getattr(self.language_model, '_t_first', _s2)\n                _ntok = sampled_tokens.shape[1]\n                inputs_driving = self.adaptors.driving(driving_input)\n"),
("                self.language.append(self.tokenizer.batch_decode(sampled_tokens, skip_special_tokens=True)[0])\n",
 "                self.language.append(self.tokenizer.batch_decode(sampled_tokens, skip_special_tokens=True)[0])\n                torch.cuda.synchronize(); _s3 = time.perf_counter()\n                self.stage = dict(embed_ms=(_s1-_s0)*1e3, prefill_ms=(_s_first-_s1)*1e3, decode_ms=(_s2-_s_first)*1e3, head_ms=(_s3-_s2)*1e3, ntok=_ntok)\n"),
("            features = self.forward_model(driving_input, adaptor_dict)\n",
 "            features = self.forward_model(driving_input, adaptor_dict)\n            torch.cuda.synchronize(); self.stage = dict(embed_ms=0.0, prefill_ms=0.0, decode_ms=0.0, head_ms=(time.perf_counter()-_s0)*1e3, ntok=0)\n"),
])

# ---- agent: flags, timers, async wrapper
edit("team_code/agent_simlingo.py", [
("        self.model.load_state_dict(torch.load(self.config_path))\n",
 "        self.model.load_state_dict(torch.load(self.config_path))\n        if os.environ.get('SL_COT') == '0':\n            self.config.use_cot = False\n"),
("        tick_data = self.tick(input_data)\n\n        # initialize DrivingInput",
 "        _t0 = time.perf_counter()\n        tick_data = self.tick(input_data)\n        _t1 = time.perf_counter()\n\n        # initialize DrivingInput"),
("        pred_speed_wps, pred_route, language = self.model(model_input)\n",
 "        torch.cuda.synchronize(); _t2 = time.perf_counter()\n"
 "        pred_speed_wps, pred_route, language = self.model(model_input)\n"
 "        torch.cuda.synchronize(); _t3 = time.perf_counter()\n"
 "        _st = getattr(self.model, 'stage', {})\n"
 "        print('CLASPR_TIMING step=%d tick_ms=%.1f model_ms=%.1f embed_ms=%.1f prefill_ms=%.1f decode_ms=%.1f head_ms=%.1f ntok=%d gpu_mem_mb=%.0f' % (self.step, (_t1-_t0)*1e3, (_t3-_t2)*1e3, _st.get('embed_ms',0), _st.get('prefill_ms',0), _st.get('decode_ms',0), _st.get('head_ms',0), _st.get('ntok',0), torch.cuda.max_memory_allocated()/2**20), flush=True)\n"),
("    @torch.no_grad()\n    def run_step(self,", "    @torch.no_grad()\n    def run_step_sync(self,"),
("    def control_pid(self,", '''    def run_step(self, input_data, timestamp, sensors=None):
        if os.environ.get('SL_ASYNC') != '1':
            return self.run_step_sync(input_data, timestamp, sensors)
        import threading
        if not hasattr(self, '_as'):
            self._as = dict(s=-1, lock=threading.Lock(), busy=False, control=None, plan_step=0,
                            t_next=time.perf_counter(), cap={}, plans=0)
        a = self._as
        a['s'] += 1
        s = a['s']
        a['cap'][s] = time.perf_counter()
        if s == 0:
            a['control'] = self.run_step_sync(input_data, timestamp, sensors)
            a['t_next'] = time.perf_counter()
            return a['control']
        with a['lock']:
            ctrl, pstep, busy = a['control'], a['plan_step'], a['busy']
            if not busy:
                a['busy'] = True
        if not busy:
            threading.Thread(target=self._plan_worker, args=(dict(input_data), timestamp, s), daemon=True).start()
        age_ms = (time.perf_counter() - a['cap'][pstep]) * 1e3
        print('CLASPR_ASYNC step=%d plan_step=%d age_steps=%d age_ms=%.1f new_plan_started=%d' % (s, pstep, s - pstep, age_ms, int(not busy)), flush=True)
        a['t_next'] += 0.05
        d = a['t_next'] - time.perf_counter()
        if d > 0:
            time.sleep(d)
        elif d < -0.5:
            a['t_next'] = time.perf_counter()
        return ctrl

    def _plan_worker(self, data, timestamp, s):
        a = self._as
        try:
            self.step = s - 1
            c = self.run_step_sync(data, timestamp, None)
            with a['lock']:
                a['control'], a['plan_step'] = c, s
                a['plans'] += 1
        except Exception as e:
            import traceback; traceback.print_exc()
        finally:
            with a['lock']:
                a['busy'] = False

    def control_pid(self,'''),
])
