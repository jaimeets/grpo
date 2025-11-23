import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_from_disk, load_dataset
from torch.utils.data import Dataset, DataLoader
import re

SYSTEM_PROMPT = (
    """
    A conversation between User and Assistant. The user asks a question, and the Assistant solves it.
    The assistant first thinks about the reasoning process in the mind and then provides the user
    with the answer. The reasoning process and answer are enclosed within <reasoning> </reasoning> and
    <answer> </answer> tags, respectively.
    Example:
    <reasoning> ... </reasoning>
    <answer>42</answer>
    """
)
TASK_SPECIFIC_INSTRUCTIONS = "The answer must be a single integer."

initial_learning_rate = 1e-5
num_epochs = 1
max_new_tokens = 256
ppo_clip_range = 0.2         # ε for PPO clipping
kl_coef = 0.005                # Multiplier for KL divergence penalty
batch_size = 1               # Prompts per batch per GPU
K = 2                        # Number of samples (responses) per prompt
ppo_epochs = 4   

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
policy_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
policy_model.train()

ref_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
ref_model.eval()

for p in ref_model.parameters():
    p.requires_grad=False

optimizer = torch.optim.AdamW(policy_model.parameters(), lr=initial_learning_rate)

train_data = load_from_disk("gsm8k")["train"]   

class WrapperDataset(Dataset):
    def __init__(self, hf_dataset):
        self.data = hf_dataset
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        return item['question'], item['answer']
    
train_data = WrapperDataset(train_data)

def compute_format_score(batch_responses):
    """Reward function that checks if the completion has the correct format."""
    pattern = r"^<reasoning>(?:(?!</reasoning>).)*</reasoning>\n<answer>(?:(?!</answer>).)*</answer>$"
    matches = [bool(re.match(pattern, g_a)) for g_a in batch_responses]
    format_scores = [1.0 if match else 0.0 for match in matches]
    return format_scores

def compute_reward(batch_answers, answers):
    """Reward function that checks if the answer is correct."""
    reward_scores = [2.0 if g_a == a else 0.0 for g_a, a in zip(batch_answers, answers)]
    return reward_scores
    
def extract_xml_answer(text: str) -> str:
    try:
        answer = text.split("<answer>")[-1].split("</answer>")[0].strip()
        return answer
    except IndexError:
        return ""
def extract_hash_answer(text: str) -> str | None:
    try:
        return text.split("####")[1].strip()
    except IndexError:
        return None

def collate_fn(batch):
    prompts, answers = [], []
    for question, answer in batch:
        chat_prompt = [
            {'role': 'system', 'content': SYSTEM_PROMPT + "\n" + TASK_SPECIFIC_INSTRUCTIONS},
            {'role': 'user', 'content': "What is 2+2?"},
            {'role': 'assistant', 'content': "<reasoning>To calculate 2+2, we simply add the numbers together: 2 + 2 = 4.</reasoning>\n<answer>4</answer>"},
            {'role': 'user', 'content': question}
        ]
        prompt = tokenizer.apply_chat_template(
            chat_prompt,
            tokenize = False,
            add_generation_prompt = True
        )
        prompts.append(prompt)
        answers.append(extract_hash_answer(answer))

    return prompts, answers

train_loader = DataLoader(
    train_data, batch_size=batch_size, collate_fn=collate_fn    
)

max_steps = len(train_loader)
print(f"⚙️  It will run {max_steps} steps per epoch.")


for epoch in range(num_epochs):
    for step, (prompts, answers) in enumerate(train_loader):
        prompts_enc = tokenizer(prompts, return_tensors='pt', padding=True, padding_side='left' ,truncation=True)
        input_ids = prompts_enc["input_ids"]
        attention_mask = prompts_enc["attention_mask"]
        #GENERATING SAMPLES AKA SEARCHING
        policy_model.eval()
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                explore_generations=policy_model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    num_return_sequences=K,
                    top_p=0.9,
                    temperature=1.0,
                    eos_token_id=tokenizer.eos_token_id
                ) # (batch_size * K, prompt_len + max_new_tokens)
        policy_model.train()
        prompt_len = input_ids.shape[1]
        batch_size = input_ids.shape[0]

        batch_attention_mask = ((explore_generations != tokenizer.pad_token_id) & (explore_generations != tokenizer.eos_token_id)).long()
        batch_action_mask = batch_attention_mask.clone()
        batch_action_mask[:, :prompt_len] = 0
        labels = explore_generations.clone()
        labels[batch_action_mask==0] = -100

        #getting logprobs for policy model
        policy_model.eval()
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_old = policy_model(explore_generations,  batch_attention_mask, use_cache=False)
            logits_old = out_old.logits # [batch_size * K, seq_len, vocab_size]
        policy_model.train()

        # shift logits and labels
        logits_old = logits_old[:, :-1, :].contiguous() # [batch_size * K, seq_len - 1, vocab_size]
        labels_old = labels[:, 1:].contiguous() # [batch_size * K, seq_len - 1]

        logprobs_old = -F.cross_entropy(logits_old.view(-1, logits_old.shape[-1]), labels_old.view(-1), reduction = 'none', ignore_index=-100
        ).view(logits_old.shape[0], -1) # [batch_size * K, seq_len - 1]

        logprobs_old = logprobs_old.view(batch_size, K, -1) # [batch_size, K, seq_len - 1]

        #getting logprobs for ref models
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_ref = ref_model(explore_generations,  batch_attention_mask, use_cache=False)
            logits_ref = out_ref.logits # [batch_size * K, seq_len, vocab_size]
        # shift logits and labels
        logits_ref = logits_ref[:, :-1, :].contiguous() # [batch_size * K, seq_len - 1, vocab_size]
        labels_ref = labels[:, 1:].contiguous() # [batch_size * K, seq_len - 1]
        logprobs_ref = -F.cross_entropy(
            logits_ref.view(-1, logits_ref.shape[-1]), labels_ref.view(-1), reduction = 'none', ignore_index=-100
        ).view(logits_ref.shape[0], -1) # [batch_size * K, seq_len - 1]
        logprobs_ref = logprobs_ref.view(batch_size, K, -1) # [batch_size, K, seq_len - 1]



        batch_responses_ids = explore_generations[:, prompt_len:] # (batch_size*K, response_length) right pad
        batch_responses = tokenizer.batch_decode(batch_responses_ids, skip_special_tokens = True) # (batch_size*K, response_text_length)
        batch_answers = [extract_xml_answer(batch_responses[i]) for i in range(len(batch_responses))]
        answers_K = [a for a in answers for _ in range(K)]
        batch_format_scores = compute_format_score(batch_responses) # (batch_size*K, 1)
        batch_reward_scores = compute_reward(batch_answers, answers_K) # (batch_size*K, 1)
        batch_rewards = torch.tensor([bfs + brs for bfs, brs in zip(batch_format_scores, batch_reward_scores)], dtype=torch.float16)
        batch_rewards = batch_rewards.view(batch_size, K) # (batch_size, K)
        batch_advantages = (batch_rewards - batch_rewards.mean(dim = -1, keepdim = True)) / batch_rewards.std(dim = -1, keepdim = True).clamp_min(1e-6)

        batch_advantages = batch_advantages.unsqueeze(2).expand_as(logprobs_ref) # [batch_size, K, seq_len - 1]

        for ppo_epoch in range(ppo_epochs):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out_new = policy_model(explore_generations,  batch_attention_mask, use_cache = False)
            logits_new = out_new.logits # [batch_size * K, seq_len, vocab_size]
            # shift logits and labels
            logits_new = logits_new[:, :-1, :].contiguous() # [batch_size * K, seq_len - 1, vocab_size]
            labels_new = labels[:, 1:].contiguous() # [batch_size * K, seq_len - 1]
            logprobs_new = -F.cross_entropy(
                logits_new.view(-1, logits_new.shape[-1]), labels_new.view(-1), reduction = 'none', ignore_index=-100
            ).view(logits_new.shape[0], -1) # [batch_size * K, seq_len - 1]
            logprobs_new = logprobs_new.view(batch_size, K, -1) # [batch_size, K, seq_len - 1]

            valid_mask = batch_action_mask[:, :-1].contiguous().float().view(batch_size, K, -1)
            # compute prob ratios
            ratio = torch.exp(logprobs_new - logprobs_old) # [batch_size, K, seq_len - 1]
            ratio_clipped = torch.clamp(ratio, 1.0 - ppo_clip_range, 1.0 + ppo_clip_range) # [batch_size, K, seq_len - 1]
            individual_ppo_reward = torch.min(ratio * batch_advantages, ratio_clipped * batch_advantages) # [batch_size, K, seq_len - 1]
            # compute KL penalty
            ratio_ref_log = logprobs_ref - logprobs_new # [batch_size, K, seq_len - 1]
            ratio_ref = torch.exp(ratio_ref_log) # [batch_size, K, seq_len - 1]
            individual_kl_penality = ratio_ref - ratio_ref_log - 1 # [batch_size, K, seq_len - 1]
            # compute the overall GRPO loss
            sum_loss_ave_response = (individual_ppo_reward - kl_coef * individual_kl_penality).sum(dim = -1) # [batch_size, K]
            count_ave_response = valid_mask.sum(dim = -1) # [batch_size, K]
            reward_ave_response = sum_loss_ave_response / count_ave_response # [batch_size, K]
            grpo_loss = -reward_ave_response.mean()

            loss_ = 0.0
            loss_ += grpo_loss.detach()
            print(f'grpo training loss at step {step} with ppo epoch {ppo_epoch} is: {loss_:.4f}')

            grpo_loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none = True)