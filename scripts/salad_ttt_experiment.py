import torch
import time
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from copy import deepcopy

# 사용자가 요청한 Qwen3-0.6B에 가장 근접하고 사용 가능한 Qwen2.5-0.5B 모델을 사용합니다.
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct" 
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[{device.upper()}] Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(device)
model.eval()

# TriviaQA 샘플 10개 준비
qa_pairs = [
    ("What is the capital of France?", "Paris"),
    ("Who wrote 'Romeo and Juliet'?", "William Shakespeare"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("In what year did the Titanic sink?", "1912"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ("What is the longest river in the world?", "Nile"),
    ("How many continents are there on Earth?", "Seven"),
    ("What is the hardest natural substance on Earth?", "Diamond"),
    ("Who was the first person to walk on the moon?", "Neil Armstrong")
]

def check_accuracy(pred, label):
    return 1 if label.lower() in pred.lower() else 0

results = []

print("\n" + "="*50)
print("Starting SALAD-TTT (Test-Time Training) Experiment")
print("="*50)

for q_idx, (question, answer) in enumerate(qa_pairs):
    print(f"\n[Question {q_idx+1}/10] {question}")
    
    # Prompt 포맷팅
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # ---------------------------------------------------------
    # 1. Base Model Generation (원본 업데이트 없음)
    # ---------------------------------------------------------
    start_time = time.time()
    with torch.no_grad():
        base_outputs = model.generate(
            **inputs, 
            max_new_tokens=15, 
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False
        )
    base_time = time.time() - start_time
    base_response = tokenizer.decode(base_outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    base_acc = check_accuracy(base_response, answer)
    
    # ---------------------------------------------------------
    # 2. SALAD-TTT Process (선택적 업데이트)
    # ---------------------------------------------------------
    ttt_start_time = time.time()
    
    # (A) & (B) 수렴 신호 대신 고정된 레이어 사용
    # Qwen2.5-0.5B-Instruct는 총 24개의 레이어(L0~L23)를 가집니다.
    # 요청하신 후반부 레이어(L29, L31, L32, L33)를 현재 모델에 맞게 
    # 끝에서부터 비율적으로 매핑하여 L19, L21, L22, L23으로 조정하여 사용합니다.
    top_layer_indices = [6, 19, 21, 22, 23]
    
    print(f"  [Selected Layers] 고정된 레이어 사용: {top_layer_indices}")
    
    # (C) 가중치 백업 및 Gradient 활성화
    # 전체 파라미터 freeze
    for param in model.parameters():
        param.requires_grad = False
        
    saved_weights = {}
    for layer_idx in top_layer_indices:
        layer = model.model.layers[layer_idx]
        # 원본 가중치 깊은 복사(copy 저장)
        saved_weights[layer_idx] = {name: param.clone().detach() for name, param in layer.named_parameters()}
        # 해당 레이어만 unfreeze
        for param in layer.parameters():
            param.requires_grad = True
            
    # (D) TTT 업데이트 (Entropy Minimization 활용)
    model.train()
    # 학습률: 1e-7로 하향
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-7)
    
    optimizer.zero_grad()
    # Entropy Minimization: 모델이 자신의 예측에 대해 더 확신을 갖도록 유도
    import torch.nn.functional as F
    outputs_train = model(**inputs)
    logits = outputs_train.logits
    
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    # H = - sum(p * log(p))
    loss = -(probs * log_probs).sum(dim=-1).mean()
    
    loss.backward()
    optimizer.step()
    
    # (E) 두 번째 Forward Pass: 업데이트 후 답변 생성
    model.eval()
    with torch.no_grad():
        ttt_outputs_gen = model.generate(
            **inputs, 
            max_new_tokens=15, 
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False
        )
    ttt_process_time = time.time() - ttt_start_time
    
    ttt_response = tokenizer.decode(ttt_outputs_gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    ttt_acc = check_accuracy(ttt_response, answer)
    
    # (F) 가중치 원복 (다음 질문을 위해)
    for layer_idx in top_layer_indices:
        layer = model.model.layers[layer_idx]
        for name, param in layer.named_parameters():
            param.data.copy_(saved_weights[layer_idx][name])
            param.requires_grad = False
            
    # ---------------------------------------------------------
    # 3. 비교 출력
    # ---------------------------------------------------------
    print("\n  [결과 비교]")
    print(f"  - 원본 답변: {base_response} (Acc: {base_acc}, Time: {base_time:.2f}s)")
    print(f"  - TTT 답변 : {ttt_response} (Acc: {ttt_acc}, Time: {ttt_process_time:.2f}s)")
    
    results.append({
        "question": question,
        "base_acc": base_acc,
        "ttt_acc": ttt_acc,
        "base_time": base_time,
        "ttt_time": ttt_process_time
    })

# ==========================================
# 종합 결과 통계
# ==========================================
base_total_acc = sum(r["base_acc"] for r in results) / len(results)
ttt_total_acc = sum(r["ttt_acc"] for r in results) / len(results)
base_avg_time = sum(r["base_time"] for r in results) / len(results)
ttt_avg_time = sum(r["ttt_time"] for r in results) / len(results)

print("\n" + "="*50)
print("Experiment Summary")
print("="*50)
print(f"Base Accuracy: {base_total_acc * 100:.1f}%")
print(f"SALAD-TTT Accuracy: {ttt_total_acc * 100:.1f}%")
print(f"Base 평균 소요 시간: {base_avg_time:.3f}s / 질문")
print(f"SALAD-TTT 평균 소요 시간: {ttt_avg_time:.3f}s / 질문 (오버헤드: {ttt_avg_time - base_avg_time:.3f}s)")
print("="*50)
