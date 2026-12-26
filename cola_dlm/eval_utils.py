import re
import json

import difflib
from rouge_score import rouge_scorer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def compute_rouge(hypotheses, references):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rL = [], [], []
    for hyp, ref in zip(hypotheses, references):
        s = scorer.score(ref, hyp)
        r1.append(s["rouge1"].fmeasure * 100)
        r2.append(s["rouge2"].fmeasure * 100)
        rL.append(s["rougeL"].fmeasure * 100)
    
    return r1, r2, rL


def get_first_word(text):
    norm_text = normalize_text(text)
    parts = norm_text.split()
    if parts:
        return parts[0]
    return ""


def normalize_text(text):
    if text is None:
        return ""
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = " ".join(text.split())
    return text


def calculate_similarity(text1, text2):
    norm_t1 = normalize_text(text1)
    norm_t2 = normalize_text(text2)
    if not norm_t1 and not norm_t2:
        return 1.0
    matcher = difflib.SequenceMatcher(None, norm_t1, norm_t2)
    return matcher.ratio()


def extract_mmlu_choice_letter(text, choices):
    max_choices = min(len(choices), 26)
    if max_choices == 0:
        return ""
    answer_segment = extract_answer_segment(text)
    for candidate in [answer_segment, text]:
        letter = extract_choice_letter(candidate, max_choices=max_choices)
        if letter:
            return letter
        letter = match_choice_by_text(candidate, choices)
        if letter:
            return letter
    return ""


def extract_gt_mmlu_choice_letter(gt_text, choices):
    max_choices = min(len(choices), 26)
    if max_choices == 0:
        return ""
    letter = extract_choice_letter(gt_text, max_choices=max_choices)
    if letter:
        return letter
    return match_choice_by_text(gt_text, choices)


def extract_answer_segment(text):
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    for line in reversed(lines):
        m = re.search(r"(?i)\b(?:final\s+answer|answer)\b\s*(?:is|=|:|：)?\s*(.+)$", line)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return raw


def extract_choice_letter(text, max_choices=26):
    if text is None:
        return ""
    raw = str(text).strip()
    if not raw:
        return ""

    m = re.fullmatch(r"[\(\[]?\s*([A-Za-z])\s*[\)\]]?\.?", raw)
    if m:
        letter = m.group(1).upper()
        if 0 <= (ord(letter) - 65) < max_choices:
            return letter

    keyword_pattern = re.compile(
        r"(?i)\b(?:final\s+answer|answer|option|choice)\b\s*(?:is|=|:|：)?\s*[\(\[]?\s*([A-Za-z])\s*[\)\]]?(?=\s|$|[.,;:!?])"
    )
    matches = keyword_pattern.findall(raw)
    if matches:
        letter = matches[-1].upper()
        if 0 <= (ord(letter) - 65) < max_choices:
            return letter

    if len(raw) <= 40:
        bracket_matches = re.findall(r"[\(\[]\s*([A-Za-z])\s*[\)\]]", raw)
        if bracket_matches:
            letter = bracket_matches[-1].upper()
            if 0 <= (ord(letter) - 65) < max_choices:
                return letter
    return ""


def match_choice_by_text(text, choices):
    if text is None or not choices:
        return ""
    norm_text = normalize_text(text)
    if not norm_text:
        return ""

    for i, choice in enumerate(choices):
        if normalize_text(choice) == norm_text:
            return chr(65 + i)

    cleaned = re.sub(
        r"(?i)^(the\s+)?(correct\s+)?(final\s+)?(answer|option|choice)\b\s*(is|=|:|：)?\s*", "", str(text)
    ).strip()
    norm_cleaned = normalize_text(cleaned)
    if not norm_cleaned:
        return ""

    for i, choice in enumerate(choices):
        if normalize_text(choice) == norm_cleaned:
            return chr(65 + i)

    contained = [
        i for i, choice in enumerate(choices) if normalize_text(choice) and normalize_text(choice) in norm_cleaned
    ]
    if len(contained) == 1:
        return chr(65 + contained[0])

    best_idx, best_score = -1, 0.0
    for i, choice in enumerate(choices):
        score = calculate_similarity(cleaned, choice)
        if score > best_score:
            best_idx = i
            best_score = score
    if best_idx >= 0 and best_score >= 0.9:
        return chr(65 + best_idx)
    return ""


def get_score(gen, gt, task='nwp', choices=list(), threshold=1.0):
    if task == 'nwp':
        word_gen = get_first_word(gen)
        word_gt = get_first_word(gt)
        score = 1.0 if word_gen == word_gt else 0.0

    elif task == 'choice':
        pred_choice = extract_mmlu_choice_letter(gen, choices)
        gt_choice = extract_gt_mmlu_choice_letter(gt, choices)

        if pred_choice and gt_choice and pred_choice == gt_choice:
            score = 1.0
        else:
            sim_score = calculate_similarity(gen, gt)
            score = 1.0 if sim_score >= threshold else sim_score

    else:
        score = calculate_similarity(gen, gt)

    return score


class GenPerplexityScorer(object):
    def __init__(self, scoring_model_path_or_name, device, batch_size=64, max_length=128):
        self.scoring_model_path_or_name = scoring_model_path_or_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(scoring_model_path_or_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        if not hasattr(self.tokenizer, 'sos_token') or self.tokenizer.sos_token is None:
            self.tokenizer.sos_token = self.tokenizer.eos_token
            self.tokenizer.sos_token_id = self.tokenizer.eos_token_id

        self.scoring_model = AutoModelForCausalLM.from_pretrained(
            self.scoring_model_path_or_name,
            dtype=torch.bfloat16,
        ).to(self.device).eval()


    @torch.no_grad()
    def _compute_batch_nlls(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        input_ids = torch.cat([torch.full((input_ids.shape[0], 1), fill_value=self.tokenizer.sos_token_id, dtype=torch.long, device=self.device), input_ids], dim=1)
        attention_mask = torch.cat([torch.ones((input_ids.shape[0], 1), dtype=torch.long, device=self.device), attention_mask], dim=1)

        logits = self.scoring_model(input_ids=input_ids, attention_mask=attention_mask).logits
        targets = input_ids[:, 1:]
        logits_pred = logits[:, :-1]
        log_normalizers = torch.logsumexp(logits_pred.to(torch.float32), dim=-1)
        target_logits = logits_pred.gather(-1, targets.unsqueeze(-1)).squeeze(-1).to(torch.float32)
        nlls = log_normalizers - target_logits
        return nlls


    def score(self, sequences):
        tokenized_sequences = self.tokenizer(
            sequences,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=self.max_length
        )
        input_ids = tokenized_sequences['input_ids']
        attention_masks = tokenized_sequences['attention_mask']

        values = list()
        tokens_seen = list()

        for batch_start in range(0, len(sequences), self.batch_size):
            batch_end = batch_start + self.batch_size
            batch_samples = input_ids[batch_start: batch_end].to(self.device)
            batch_attn_mask = attention_masks[batch_start: batch_end].to(self.device)

            nlls = self._compute_batch_nlls(batch_samples, batch_attn_mask)
            nlls = nlls.masked_fill(batch_attn_mask == 0, 0.0)

            values.append(nlls.detach().cpu())
            tokens_seen.append(batch_attn_mask.sum(-1).cpu())

        values = torch.cat(values).sum(axis=-1)
        tokens_seen = torch.cat(tokens_seen)
        per_sample_ppl = torch.exp(values / tokens_seen)

        return per_sample_ppl