import onnxruntime
import torch
import numpy as np
import argparse
import os
import sys
import time
import librosa
import soundfile as sf
import re
import json
from transformers import AutoTokenizer

# Setup paths
cwd = os.path.dirname(os.path.abspath(__file__))
sys.path.append(cwd)
sys.path.append(os.path.join(cwd, "GPT_SoVITS"))

from GPT_SoVITS.text.LangSegmenter import LangSegmenter
from GPT_SoVITS.text import cleaned_text_to_sequence
from GPT_SoVITS.text.cleaner import clean_text

def split_text(text):
    text = text.strip("\n")
    if not text:
        return []
    sentence_delimiters = r'([。！？.!?…\n])'
    parts = re.split(sentence_delimiters, text)
    sentences = []
    for i in range(0, len(parts) - 1, 2):
        sentences.append(parts[i] + parts[i + 1])
    if len(parts) % 2 == 1:
        sentences.append(parts[-1])
    sentences = [s.strip() for s in sentences if s.strip()]
    merged = []
    current = ""
    for s in sentences:
        if len(current) + len(s) < 20:
            current += s
        else:
            if current:
                merged.append(current)
            current = s
    if current:
        merged.append(current)
    return merged

def sample_topk(topk_values, topk_indices, temperature=1.0, top_p=1.0, top_k=None):
    # topk_values/topk_indices come from torch.topk (top-50, sorted descending); filters run over those candidates
    keep = np.ones(topk_values.shape, dtype=bool)
    if top_p < 1.0:
        probs = np.exp(topk_values - np.max(topk_values, axis=-1, keepdims=True))
        probs /= np.sum(probs, axis=-1, keepdims=True)
        remove = np.cumsum(probs, axis=-1) > top_p
        remove[..., 1:] = remove[..., :-1].copy()
        remove[..., 0] = False
        keep &= ~remove
    if top_k is not None and top_k > 0:
        keep[..., int(min(top_k, topk_values.shape[-1])):] = False
    logits = topk_values / temperature if temperature != 1.0 else topk_values
    logits = np.where(keep, logits, -np.inf)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    samples = []
    for i in range(probs.shape[0]):
        choice = np.random.choice(len(probs[i]), p=probs[i])
        samples.append(topk_indices[i, choice])
    return np.array(samples, dtype=np.int64)[:, None]

class GPTSoVITS_ONNX_Streaming_Inference:
    def __init__(self, onnx_dir, bert_path, device="cpu", gpu_mem_limit=None):
        self.onnx_dir = onnx_dir
        self.device = device
        
        so = onnxruntime.SessionOptions()
        so.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        if device == "cuda":
            cuda_options = {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}
            if gpu_mem_limit is not None and gpu_mem_limit > 0:
                limit_in_bytes = int(gpu_mem_limit * 1024 * 1024 * 1024)
                cuda_options["gpu_mem_limit"] = limit_in_bytes
                print(f"限制最大显存使用为: {gpu_mem_limit} GB ({limit_in_bytes} bytes)")
            self.providers = [("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"]
        else:
            self.providers = ["CPUExecutionProvider"]
        
        self.sess_ssl = onnxruntime.InferenceSession(f"{onnx_dir}/ssl.onnx", sess_options=so, providers=self.providers)
        self.sess_bert = onnxruntime.InferenceSession(f"{onnx_dir}/bert.onnx", sess_options=so, providers=self.providers)
        self.sess_vq = onnxruntime.InferenceSession(f"{onnx_dir}/vq_encoder.onnx", sess_options=so, providers=self.providers)
        self.sess_gpt_enc = onnxruntime.InferenceSession(f"{onnx_dir}/gpt_encoder.onnx", sess_options=so, providers=self.providers)
        self.sess_gpt_step = onnxruntime.InferenceSession(f"{onnx_dir}/gpt_step.onnx", sess_options=so, providers=self.providers)
        self.sess_sovits = onnxruntime.InferenceSession(f"{onnx_dir}/sovits.onnx", sess_options=so, providers=self.providers)
        self.sess_spectrogram = onnxruntime.InferenceSession(f"{onnx_dir}/spectrogram.onnx", sess_options=so, providers=self.providers)
        self.sess_sv_embedding = onnxruntime.InferenceSession(f"{onnx_dir}/sv_embedding.onnx", sess_options=so, providers=self.providers)
        
        self.tokenizer = AutoTokenizer.from_pretrained(bert_path)
        
        # Load Config for Native ONNX Inference
        config_path = f"{onnx_dir}/config.json"
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}. Please export ONNX with the latest export_onnx.py.")
        
        with open(config_path, "r", encoding="utf-8") as f:
            self.hps = json.load(f)
        
        self.version = self.hps.get("model", {}).get("version", "v2")
        print(f"Detected model version: {self.version}")
        self.hps["model"]["semantic_frame_rate"] = "25hz"

        # Detect Model Precision from GPT Encoder inputs
        self.precision = np.float32
        try:
            for node in self.sess_gpt_enc.get_inputs():
                if node.name == "bert_feature" and node.type == 'tensor(float16)':
                    self.precision = np.float16
                    print("Detected FP16 model inputs. Enabling FP16 inference mode.")
                    break
        except:
            pass
        
        # Detect cache dtype for GPT Step
        self.cache_dtype = np.float32
        try:
            for node in self.sess_gpt_step.get_inputs():
                if node.name == "k_cache" and node.type == 'tensor(float16)':
                    self.cache_dtype = np.float16
                    break
        except:
            pass
        
        self.warmup()

    def warmup(self):
        """
        全链路预热模型
        包含 Text Cleaner (Jieba/CMU Dict加载) 和 ONNX Session 初始化
        """
        print("Warming up all components (Text Cleaner + ONNX)...")

        # Text Cleaner Warmup (加载字典)
        try:
            _ = clean_text("预热", "zh", self.version)
            _ = clean_text("Warmup", "en", self.version)
        except Exception as e:
            print(f"Text Cleaner Warmup Warning: {e}")

        # ONNX Models Warmup
        try:
            # SSL & VQ
            dummy_audio = np.zeros((1, 48000), dtype=self.precision)
            self.run_sess(self.sess_ssl, {"audio": dummy_audio})
            dummy_ssl = np.zeros((1, 768, 150), dtype=self.precision)
            self.run_sess(self.sess_vq, {"ssl_content": dummy_ssl})

            # BERT
            dummy_ids = np.zeros((1, 256), dtype=np.int64)
            self.sess_bert.run(["hidden_states"], {
                "input_ids": dummy_ids,
                "attention_mask": dummy_ids,
                "token_type_ids": dummy_ids
            })

            # GPT Encoder
            dummy_phones = np.zeros((1, 256), dtype=np.int64)
            dummy_bert = np.zeros((1, 1024, 256), dtype=self.precision)
            dummy_prompt = np.zeros((1, 50), dtype=np.int64)
            dummy_len = np.array([256], dtype=np.int64)
            self.run_sess(self.sess_gpt_enc, {
                "phoneme_ids": dummy_phones,
                "phoneme_ids_len": dummy_len,
                "prompts": dummy_prompt,
                "bert_feature": dummy_bert
            })

            print("  - Warming up spectrogram model...")
            dummy_wav_spec = np.zeros((1, 48000), dtype=self.precision)
            self.run_sess(self.sess_spectrogram, {"audio": dummy_wav_spec})

            print("  - Warming up sv_embedding model...")
            dummy_wav_sv = np.zeros((1, 16000), dtype=self.precision)
            self.run_sess(self.sess_sv_embedding, {"audio": dummy_wav_sv})

            # SoVITS Warmup
            print("  - Warming up SoVITS...")
            dummy_sem = np.zeros((1, 1, 128), dtype=np.int64)
            dummy_seq = np.zeros((1, 64), dtype=np.int64)
            dummy_spec = np.zeros((1, 1025, 100), dtype=self.precision)
            
            sv_size = 20480 if "Pro" in self.version else 512
            dummy_emb = np.zeros((1, sv_size), dtype=self.precision)

            self.run_sess(self.sess_sovits, {
                "pred_semantic": dummy_sem,
                "text_seq": dummy_seq,
                "refer_spec": dummy_spec,
                "sv_emb": dummy_emb,
                "noise_scale": np.array([0.5], dtype=np.float32),
                "speed": np.array([1.0], dtype=np.float32),
            })

        except Exception as e:
            print(f"ONNX Warmup partial warning: {e}")

        print("Warmup complete.")

    def run_sess(self, sess, inputs):
        input_meta = sess.get_inputs()
        actual_inputs = {}
        for i in input_meta:
            if i.name in inputs:
                val = inputs[i.name]
                if isinstance(val, np.ndarray):
                    if i.type == 'tensor(float16)' and val.dtype != np.float16:
                        val = val.astype(np.float16)
                    elif i.type == 'tensor(float)' and val.dtype != np.float32:
                        val = val.astype(np.float32)
                    elif i.type == 'tensor(int64)' and val.dtype != np.int64:
                        val = val.astype(np.int64)
                actual_inputs[i.name] = val
        outputs = sess.run(None, actual_inputs)
        return outputs

    def get_bert_feature(self, text, word2ph, language):
        if language != "zh": return None
        inputs = self.tokenizer(text, return_tensors="np")
        input_ids = inputs["input_ids"].astype(np.int64)
        attention_mask = inputs["attention_mask"].astype(np.int64)
        token_type_ids = inputs["token_type_ids"].astype(np.int64)
        hidden_states = self.sess_bert.run(["hidden_states"], {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids
        })[0]
        res = hidden_states[0][1:-1]
        phone_level_feature = []
        for i in range(len(word2ph)):
            repeat_feature = np.tile(res[i], (word2ph[i], 1))
            phone_level_feature.append(repeat_feature)
        phone_level_feature = np.concatenate(phone_level_feature, axis=0)
        return phone_level_feature.T

    def get_bert_inf(self, phones, word2ph, norm_text, language):
        language = language.replace("all_", "")
        if language == "zh":
            bert = self.get_bert_feature(norm_text, word2ph, language)
        else:
            bert = np.zeros(
                (1024, len(phones)),
                dtype=self.precision
            )
        return bert

    def get_phones_and_bert(self, text, language, version, default_lang=None):
        text = re.sub(r' {2,}', ' ', text)
        textlist = []
        langlist = []
        if language == "all_zh":
            for tmp in LangSegmenter.getTexts(text, "zh"):
                langlist.append(tmp["lang"])
                textlist.append(tmp["text"])
        elif language == "all_yue":
            for tmp in LangSegmenter.getTexts(text, "zh"):
                if tmp["lang"] == "zh":
                    tmp["lang"] = "yue"
                langlist.append(tmp["lang"])
                textlist.append(tmp["text"])
        elif language == "all_ja":
            for tmp in LangSegmenter.getTexts(text, "ja"):
                langlist.append(tmp["lang"])
                textlist.append(tmp["text"])
        elif language == "all_ko":
            for tmp in LangSegmenter.getTexts(text, "ko"):
                langlist.append(tmp["lang"])
                textlist.append(tmp["text"])
        elif language == "en":
            langlist.append("en")
            textlist.append(text)
        elif language == "auto":
            for tmp in LangSegmenter.getTexts(text, default_lang=default_lang):
                langlist.append(tmp["lang"])
                textlist.append(tmp["text"])
        elif language == "auto_yue":
            for tmp in LangSegmenter.getTexts(text, default_lang=default_lang):
                if tmp["lang"] == "zh":
                    tmp["lang"] = "yue"
                langlist.append(tmp["lang"])
                textlist.append(tmp["text"])
        else:
            for tmp in LangSegmenter.getTexts(text):
                if langlist:
                    if (tmp["lang"] == "en" and langlist[-1] == "en") or (tmp["lang"] != "en" and langlist[-1] != "en"):
                        textlist[-1] += tmp["text"]
                        continue
                if tmp["lang"] == "en":
                    langlist.append(tmp["lang"])
                else:
                    langlist.append(language.replace("all_", ""))
                textlist.append(tmp["text"])

        phones_list = []
        bert_list = []
        norm_text_list = []
        for i in range(len(textlist)):
            lang = langlist[i]
            phones, word2ph, norm_text = clean_text(textlist[i], lang, version)
            phones = cleaned_text_to_sequence(phones, version)
            bert = self.get_bert_inf(phones, word2ph, norm_text, lang)
            phones_list.append(phones)
            norm_text_list.append(norm_text)
            bert_list.append(bert)

        bert = np.concatenate(bert_list, axis=1)
        phones = sum(phones_list, [])
        norm_text = "".join(norm_text_list)

        return phones, bert.astype(self.precision), norm_text

    def _to_ort(self, data):
        if self.device != "cuda": return onnxruntime.OrtValue.ortvalue_from_numpy(data)
        return onnxruntime.OrtValue.ortvalue_from_numpy(data, "cuda", 0)

    def infer_stream(self, ref_wav_path, prompt_text, prompt_lang, text, text_lang,
                     top_k=15, top_p=1.0, temperature=1.0, noise_scale=0.35, speed=1.0, chunk_length=24, pause_length=0.3):
        
        t_ref_audio = 0.0
        t_text_proc = 0.0
        t_gpt_enc = 0.0
        t_gpt_dec = 0.0
        t_sovits = 0.0
        steps = 0
        t_total_start = time.perf_counter()
        t_first_packet = 0.0
        total_audio_len = 0
        is_first_yield = True

        # SSL + VQ
        t_start = time.perf_counter()
        wav16k, _ = librosa.load(ref_wav_path, sr=16000)
        wav16k_padded = np.concatenate([wav16k.astype(self.precision), np.zeros(int(16000 * 0.3), dtype=self.precision)])[None, :]
        ssl_content = self.run_sess(self.sess_ssl, {"audio": wav16k_padded})[0]
        codes = self.run_sess(self.sess_vq, {"ssl_content": ssl_content})[0]
        prompt_semantic = codes[0, 0][None, :]
        t_ref_audio += time.perf_counter() - t_start

        # Text Prep
        t_start = time.perf_counter()
        ref_phones, ref_bert, _ = self.get_phones_and_bert(prompt_text, prompt_lang, self.version)
        
        # Spectrogram extraction using ONNX
        wav_ref, _ = librosa.load(ref_wav_path, sr=self.hps["data"]["sampling_rate"])
        wav_ref = wav_ref.astype(self.precision)
        spec = self.run_sess(self.sess_spectrogram, {"audio": wav_ref[None, :]})[0]
        
        # SV embedding extraction using ONNX
        wav16k_sv, _ = librosa.load(ref_wav_path, sr=16000)
        wav16k_sv = wav16k_sv.astype(self.precision)
        sv_emb = self.run_sess(self.sess_sv_embedding, {"audio": wav16k_sv[None, :]})[0]
        sv_size = 20480 if "Pro" in self.version else 512
        if sv_emb.shape[-1] != sv_size:
            tmp = np.zeros((1, sv_size), dtype=self.precision)
            tmp[:, :min(sv_emb.shape[-1], sv_size)] = sv_emb[:, :min(sv_emb.shape[-1], sv_size)]
            sv_emb = tmp
        t_text_proc += time.perf_counter() - t_start

        segments = split_text(text)
        if not segments:
            print("Warning: No text segments to process.")
            return

        sr = self.hps["data"]["sampling_rate"]
        samples_per_token = int((sr // 25) / speed)
        h_len, l_len, fade_len = 512, 16, 1280
        prev_fade_out = None

        # Mute Matrix
        mute_matrix_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "GPT_SoVITS/pretrained_models/gpts1_mute_emb_sim_matrix.pt")
        mute_matrix = torch.load(mute_matrix_path, map_location="cpu").numpy() if os.path.exists(mute_matrix_path) else None

        for seg_idx, seg_text in enumerate(segments):
            print(f"Processing segment {seg_idx+1}/{len(segments)}: {seg_text}")
            curr_phones, curr_bert, _ = self.get_phones_and_bert(seg_text, text_lang, self.version, default_lang=prompt_lang)
            bert = np.concatenate([ref_bert, curr_bert], axis=1)[None, :, :]
            all_phones = np.array(ref_phones + curr_phones, dtype=np.int64)[None, :]
            
            t_start = time.perf_counter()
            topk_v, topk_i, k_cache, v_cache, x_len, y_len = self.run_sess(self.sess_gpt_enc, {
                "phoneme_ids": all_phones, "phoneme_ids_len": np.array([all_phones.shape[1]], dtype=np.int64),
                "prompts": prompt_semantic.astype(np.int64), "bert_feature": bert
            })
            t_gpt_enc += time.perf_counter() - t_start
            
            current_token = sample_topk(topk_v, topk_i, temperature=temperature, top_p=top_p, top_k=top_k)
            tokens = [current_token]
            
            # IO Binding setup for step
            io_binding = self.sess_gpt_step.io_binding()
            k_cache_ort = [self._to_ort(k_cache.astype(self.cache_dtype)), self._to_ort(k_cache.astype(self.cache_dtype))]
            v_cache_ort = [self._to_ort(v_cache.astype(self.cache_dtype)), self._to_ort(v_cache.astype(self.cache_dtype))]
            x_len_ort = onnxruntime.OrtValue.ortvalue_from_numpy(x_len.astype(np.int64))
            y_len_ort = onnxruntime.OrtValue.ortvalue_from_numpy(y_len.astype(np.int64))

            history_tokens = None
            chunk_queue = []
            token_counter = 0

            def decode_chunk(chunk_tokens, hist, lookahead):
                nonlocal t_sovits
                t_s = time.perf_counter()
                inp_list = []
                if hist is not None: inp_list.append(hist[:, -h_len:])
                inp_list.append(chunk_tokens)
                if lookahead is not None: inp_list.append(lookahead[:, :l_len])
                full_sem = np.concatenate(inp_list, axis=1)[:, None, :]
                
                audio = self.run_sess(self.sess_sovits, {
                    "pred_semantic": full_sem.astype(np.int64), "text_seq": np.array(curr_phones, dtype=np.int64)[None, :],
                    "refer_spec": spec, "sv_emb": sv_emb, "noise_scale": np.array([noise_scale], dtype=np.float32), "speed": np.array([speed], dtype=np.float32)
                })[0]
                
                h_samples = (hist[:, -h_len:].shape[1] if hist is not None else 0) * samples_per_token
                c_samples = chunk_tokens.shape[1] * samples_per_token
                res = audio.flatten()[h_samples : h_samples + c_samples]
                this_sovits_time = time.perf_counter() - t_s
                t_sovits += this_sovits_time
                return res, this_sovits_time

            t_dec_start = time.perf_counter()
            t_chunk_gpt_start = t_dec_start
            chunk_idx_in_seg = 0
            for i in range(1500):
                steps += 1
                src_idx = i % 2
                dst_idx = (i + 1) % 2
                
                io_binding.bind_ortvalue_input("samples", self._to_ort(current_token.astype(np.int64)))
                io_binding.bind_ortvalue_input("k_cache", k_cache_ort[src_idx])
                io_binding.bind_ortvalue_input("v_cache", v_cache_ort[src_idx])
                io_binding.bind_ortvalue_input("idx", onnxruntime.OrtValue.ortvalue_from_numpy(np.array([i], dtype=np.int64)))
                io_binding.bind_ortvalue_input("x_len", x_len_ort)
                io_binding.bind_ortvalue_input("y_len", y_len_ort)
                io_binding.bind_output("topk_values", "cpu")
                io_binding.bind_output("topk_indices", "cpu")
                io_binding.bind_ortvalue_output("k_cache_new", k_cache_ort[dst_idx])
                io_binding.bind_ortvalue_output("v_cache_new", v_cache_ort[dst_idx])
                
                self.sess_gpt_step.run_with_iobinding(io_binding)
                outputs = io_binding.get_outputs()
                current_token = sample_topk(outputs[0].numpy(), outputs[1].numpy(), temperature=temperature, top_p=top_p, top_k=top_k)
                
                if current_token[0, 0] == 1024: break
                tokens.append(current_token)
                token_counter += 1

                # Streaming split logic
                is_split = False
                if mute_matrix is not None and token_counter >= chunk_length + 2:
                    recent_tokens = np.concatenate(tokens[-token_counter:], axis=1).flatten()
                    scores = mute_matrix[recent_tokens] - 0.3
                    scores[scores < 0] = -1
                    scores[:-1] += scores[1:]
                    argmax_idx = np.argmax(scores)
                    if scores[argmax_idx] >= 0 and argmax_idx + 1 >= chunk_length:
                        split_idx = argmax_idx + 1
                        chunk_queue.append(np.concatenate(tokens[-token_counter : -token_counter + split_idx], axis=1))
                        token_counter -= split_idx
                        is_split = True
                elif mute_matrix is None and token_counter >= chunk_length:
                    chunk_queue.append(np.concatenate(tokens[-token_counter:], axis=1))
                    token_counter = 0
                    is_split = True

                if is_split and len(chunk_queue) > 1:
                    t_now = time.perf_counter()
                    t_gpt_chunk = t_now - t_chunk_gpt_start
                    t_gpt_dec += t_gpt_chunk
                    
                    curr = chunk_queue.pop(0)
                    audio_data, t_sov_chunk = decode_chunk(curr, history_tokens, chunk_queue[0])
                    if prev_fade_out is not None:
                        fade_in = np.linspace(0, 1, fade_len)
                        audio_data[:fade_len] = audio_data[:fade_len] * fade_in + prev_fade_out * (1 - fade_in)
                    prev_fade_out = audio_data[-fade_len:]
                    
                    chunk_idx_in_seg += 1
                    audio_dur = len(audio_data) / sr
                    print(f"Seg {seg_idx+1} Chunk {chunk_idx_in_seg:02d} | GPT: {t_gpt_chunk:.4f}s | SoVITS: {t_sov_chunk:.4f}s | Audio: {audio_dur:.2f}s | RTF: {(t_gpt_chunk+t_sov_chunk)/audio_dur:.4f}")
                    
                    audio_to_yield = audio_data[:-fade_len]
                    if is_first_yield:
                        t_first_packet = time.perf_counter() - t_total_start
                        is_first_yield = False
                    total_audio_len += len(audio_to_yield)
                    yield audio_to_yield

                    history_tokens = curr if history_tokens is None else np.concatenate([history_tokens, curr], axis=1)[:, -h_len:]
                    t_chunk_gpt_start = time.perf_counter()

            # Handle remaining tokens for this segment
            t_now = time.perf_counter()
            t_gpt_final = t_now - t_chunk_gpt_start
            t_gpt_dec += t_gpt_final
            
            if token_counter > 0: chunk_queue.append(np.concatenate(tokens[-token_counter:], axis=1))
            while chunk_queue:
                curr = chunk_queue.pop(0)
                next_chunk = chunk_queue[0] if chunk_queue else None
                audio_data, t_sov_chunk = decode_chunk(curr, history_tokens, next_chunk)
                if prev_fade_out is not None:
                    fade_in = np.linspace(0, 1, fade_len)
                    audio_data[:fade_len] = audio_data[:fade_len] * fade_in + prev_fade_out * (1 - fade_in)
                
                chunk_idx_in_seg += 1
                audio_dur = len(audio_data) / sr
                this_gpt_time = t_gpt_final if chunk_idx_in_seg == (chunk_idx_in_seg if not is_split else chunk_idx_in_seg) else 0 
                print(f"Seg {seg_idx+1} Chunk {chunk_idx_in_seg:02d} | GPT: {this_gpt_time:.4f}s | SoVITS: {t_sov_chunk:.4f}s | Audio: {audio_dur:.2f}s | RTF: {(this_gpt_time+t_sov_chunk)/audio_dur:.4f}")

                if next_chunk is not None or seg_idx < len(segments) - 1:
                    audio_to_yield = audio_data[:-fade_len]
                    prev_fade_out = audio_data[-fade_len:]
                else:
                    audio_to_yield = audio_data
                
                if is_first_yield:
                    t_first_packet = time.perf_counter() - t_total_start
                    is_first_yield = False
                total_audio_len += len(audio_to_yield)
                yield audio_to_yield

                history_tokens = curr if history_tokens is None else np.concatenate([history_tokens, curr], axis=1)[:, -h_len:]
                t_gpt_final = 0

            if seg_idx < len(segments) - 1 and pause_length > 0:
                pause_audio = np.zeros(int(sr * pause_length))
                total_audio_len += len(pause_audio)
                yield pause_audio
                prev_fade_out = None # Reset fade for new segment after pause

        t_total = time.perf_counter() - t_total_start
        t_step_avg = t_gpt_dec / steps if steps > 0 else 0.0
        total_audio_dur = total_audio_len / sr
        
        print("\n--- Inference Timings (Streaming) ---")
        print(f"Ref Audio (SSL+VQ):   {t_ref_audio:.4f}s")
        print(f"Text (Cleaning+BERT): {t_text_proc:.4f}s")
        print(f"GPT Encoder:          {t_gpt_enc:.4f}s")
        print(f"GPT Decoding:         {t_gpt_dec:.4f}s ({steps} steps, {t_step_avg:.5f}s/step, {1/t_step_avg if t_step_avg > 0 else 0:.2f} tokens/s)")
        print(f"SoVITS Decoder:       {t_sovits:.4f}s")
        print(f"Total Time:           {t_total:.4f}s")
        print(f"-------------------------------------")
        print(f"First Packet Latency: {t_first_packet:.4f}s")
        print(f"Total Audio Duration: {total_audio_dur:.3f}s")
        if total_audio_dur > 0:
            print(f"Real Time Factor (RTF): {t_total / total_audio_dur:.4f}")
        else:
            print(f"Real Time Factor (RTF): N/A (No audio generated)")
        print("-------------------------------------\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx_dir", default="onnx_export/firefly_v2_proplus_fp16")
    parser.add_argument("--ref_audio", required=True)
    parser.add_argument("--ref_text", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", default="out_onnx_stream.wav")
    parser.add_argument("--ref_lang", default="zh")
    parser.add_argument("--lang", default="zh")
    parser.add_argument("--bert_path", default="pretrained_models/chinese-roberta-wwm-ext-large")
    parser.add_argument("--pause_length", type=float, default=0.3)
    parser.add_argument("--gpu_mem_limit", type=float, default=None, help="限制最大显存使用 (GB)")
    args = parser.parse_args()

    infer = GPTSoVITS_ONNX_Streaming_Inference(
        args.onnx_dir, args.bert_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
        gpu_mem_limit=args.gpu_mem_limit
    )
    full_audio = []
    for chunk in infer.infer_stream(args.ref_audio, args.ref_text, args.ref_lang, args.text, args.lang, pause_length=args.pause_length):
        full_audio.append(chunk)
    if full_audio:
        sf.write(args.output, np.concatenate(full_audio), infer.hps["data"]["sampling_rate"])
        print(f"Saved to {args.output}")
