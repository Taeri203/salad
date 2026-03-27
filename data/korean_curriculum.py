"""한글 커리큘럼 데이터셋 생성기: 아이들의 한글 학습 순서를 따름."""

import json
from pathlib import Path


def generate_curriculum():
    pairs = []

    # ── Stage 1: 자음/모음 단독 인식 ──
    consonants = {
        "ㄱ": "기역", "ㄴ": "니은", "ㄷ": "디귿",
        "ㄹ": "리을", "ㅁ": "미음", "ㅂ": "비읍",
        "ㅅ": "시옷", "ㅇ": "이응", "ㅈ": "지읒",
        "ㅊ": "치읓", "ㅋ": "키읔", "ㅌ": "티긑",
        "ㅍ": "피읖", "ㅎ": "히읗",
    }
    vowels = {
        "ㅏ": "아", "ㅑ": "야", "ㅓ": "어", "ㅕ": "여",
        "ㅗ": "오", "ㅛ": "요", "ㅜ": "우", "ㅠ": "유",
        "ㅡ": "으", "ㅣ": "이", "ㅐ": "애", "ㅔ": "에",
        "ㅒ": "얘", "ㅖ": "예", "ㅢ": "의", "ㅟ": "위",
        "ㅚ": "외", "ㅘ": "와", "ㅝ": "워", "ㅙ": "왜", "ㅞ": "웨",
    }

    for c, name in consonants.items():
        pairs.append({"stage": 1, "question": f"{c}은 무슨 글자야?", "answer": f"{name}입니다."})
    for v, name in vowels.items():
        pairs.append({"stage": 1, "question": f"{v}은 무슨 소리야?", "answer": f"{name} 소리입니다."})

    # ── Stage 2: 받침 없는 단순 음절 ──
    stage2_combos = [
        ("ㄱ", "ㅏ", "가"), ("ㄴ", "ㅏ", "나"), ("ㄷ", "ㅏ", "다"), ("ㄹ", "ㅏ", "라"),
        ("ㅁ", "ㅏ", "마"), ("ㅂ", "ㅏ", "바"), ("ㅅ", "ㅏ", "사"), ("ㅇ", "ㅏ", "아"),
        ("ㅈ", "ㅏ", "자"), ("ㅊ", "ㅏ", "차"), ("ㅋ", "ㅏ", "카"), ("ㅌ", "ㅏ", "타"),
        ("ㅍ", "ㅏ", "파"), ("ㅎ", "ㅏ", "하"),
        ("ㄱ", "ㅗ", "고"), ("ㄴ", "ㅗ", "노"), ("ㄷ", "ㅗ", "도"), ("ㄹ", "ㅗ", "로"),
        ("ㅁ", "ㅗ", "모"), ("ㅂ", "ㅗ", "보"), ("ㅅ", "ㅗ", "소"), ("ㅇ", "ㅗ", "오"),
        ("ㄱ", "ㅜ", "구"), ("ㄴ", "ㅜ", "누"), ("ㄷ", "ㅜ", "두"), ("ㅁ", "ㅜ", "무"),
        ("ㅂ", "ㅜ", "부"), ("ㅅ", "ㅜ", "수"), ("ㅇ", "ㅜ", "우"), ("ㅈ", "ㅜ", "주"),
        ("ㄱ", "ㅣ", "기"), ("ㄴ", "ㅣ", "니"), ("ㄷ", "ㅣ", "디"), ("ㄹ", "ㅣ", "리"),
        ("ㅁ", "ㅣ", "미"), ("ㅂ", "ㅣ", "비"), ("ㅅ", "ㅣ", "시"), ("ㅇ", "ㅣ", "이"),
        ("ㄱ", "ㅓ", "거"), ("ㄴ", "ㅓ", "너"), ("ㄷ", "ㅓ", "더"), ("ㄹ", "ㅓ", "러"),
        ("ㅁ", "ㅓ", "머"), ("ㅂ", "ㅓ", "버"), ("ㅅ", "ㅓ", "서"), ("ㅇ", "ㅓ", "어"),
    ]
    for c, v, syl in stage2_combos:
        pairs.append({"stage": 2, "question": f"{c}과 {v}를 합치면?", "answer": f"{syl}입니다."})

    # ── Stage 3: 받침 있는 음절 ──
    stage3_combos = [
        ("가", "ㄱ", "각"), ("가", "ㄴ", "간"), ("가", "ㅁ", "감"), ("가", "ㅂ", "갑"), ("가", "ㅇ", "강"),
        ("나", "ㄴ", "난"), ("나", "ㄹ", "날"), ("나", "ㅁ", "남"),
        ("다", "ㄹ", "달"), ("다", "ㄴ", "단"),
        ("마", "ㄹ", "말"), ("마", "ㅁ", "맘"), ("마", "ㄴ", "만"),
        ("바", "ㄱ", "박"), ("바", "ㅂ", "밥"), ("바", "ㄹ", "발"), ("바", "ㄴ", "반"),
        ("사", "ㄹ", "살"), ("사", "ㅇ", "상"), ("사", "ㄴ", "산"),
        ("하", "ㄴ", "한"), ("하", "ㄱ", "학"), ("하", "ㄹ", "할"),
    ]
    for base, coda, result in stage3_combos:
        pairs.append({"stage": 3, "question": f"{base}에 받침 {coda}을 붙이면?", "answer": f"{result}입니다."})

    # ── Stage 4: 단어 ──
    words = [
        ("가방", "물건을 넣어 들고 다니는 것"),
        ("나무", "땅에 뿌리를 내리고 자라는 식물"),
        ("다리", "강을 건너기 위한 구조물"),
        ("마음", "생각하고 느끼는 곳"),
        ("바람", "공기가 움직이는 것"),
        ("사랑", "소중히 여기는 마음"),
        ("아침", "하루의 시작"),
        ("저녁", "하루의 끝 무렵"),
        ("학교", "배움의 장소"),
        ("친구", "함께 지내는 사이좋은 사람"),
        ("가족", "함께 사는 가까운 사람들"),
        ("음식", "먹는 것"),
        ("하늘", "머리 위에 펼쳐진 넓은 공간"),
        ("바다", "넓고 깊은 짠물"),
        ("산", "높이 솟은 땅"),
        ("꽃", "식물의 아름다운 부분"),
    ]
    for word, meaning in words:
        pairs.append({"stage": 4, "question": f"{word}이 뭐야?", "answer": f"{meaning}입니다."})

    # ── Stage 5: 짧은 문장 ──
    sentences = [
        ("나는 학교에 갑니다.", "학교에 가는 것을 표현한 문장입니다."),
        ("오늘 날씨가 좋습니다.", "날씨를 표현한 문장입니다."),
        ("밥을 맛있게 먹었어요.", "식사를 표현한 문장입니다."),
        ("책을 읽는 것은 즐거워요.", "독서를 표현한 문장입니다."),
        ("친구와 함께 놀았어요.", "친구와의 놀이를 표현한 문장입니다."),
        ("꽃이 예쁘게 피었어요.", "꽃을 표현한 문장입니다."),
        ("하늘이 맑고 푸릅니다.", "하늘을 표현한 문장입니다."),
        ("엄마가 밥을 해주셨어요.", "엄마의 요리를 표현한 문장입니다."),
    ]
    for sent, desc in sentences:
        pairs.append({"stage": 5, "question": f"이 문장을 설명해줘: {sent}", "answer": desc})

    # ── Stage 6: 자연스러운 대화 ──
    conversations = [
        ("안녕하세요", "안녕하세요! 반갑습니다."),
        ("이름이 뭐예요?", "저는 SALAD입니다."),
        ("오늘 기분이 어때요?", "오늘 기분이 좋습니다."),
        ("감사합니다", "천만에요. 도움이 되어서 기쁩니다."),
        ("잘 지내셨어요?", "네, 잘 지냈습니다. 감사합니다."),
        ("좋아하는 음식이 뭐야?", "저는 AI라서 음식을 먹지 않습니다."),
        ("몇 살이에요?", "저는 나이가 없는 AI입니다."),
        ("어디에 살아요?", "저는 컴퓨터 안에 살고 있습니다."),
    ]
    for q, a in conversations:
        pairs.append({"stage": 6, "question": q, "answer": a})

    return pairs


def save_by_stage(pairs):
    """stage별 개별 파일 + 누적 파일 저장."""
    Path("data").mkdir(exist_ok=True)
    max_stage = max(p["stage"] for p in pairs)

    for target_stage in range(1, max_stage + 1):
        cumulative = [
            {"question": p["question"], "answer": p["answer"]}
            for p in pairs if p["stage"] <= target_stage
        ]
        path = f"data/korean_curriculum_stage{target_stage}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cumulative, f, ensure_ascii=False, indent=2)
        print(f"  {path}: {len(cumulative)}쌍 (stage 1~{target_stage} 누적)")

    all_clean = [{"question": p["question"], "answer": p["answer"]} for p in pairs]
    with open("data/korean_curriculum.json", "w", encoding="utf-8") as f:
        json.dump(all_clean, f, ensure_ascii=False, indent=2)
    print(f"  data/korean_curriculum.json: {len(all_clean)}쌍 (전체)")


def merge_with_qa(curriculum_repeat: int = 3, qa_path: str = "data/qa_996.json"):
    """커리큘럼 N배 복제 + QA 데이터 병합 → combined JSON 저장."""
    pairs = generate_curriculum()
    clean_curr = [{"question": p["question"], "answer": p["answer"]} for p in pairs]

    with open(qa_path, "r", encoding="utf-8") as f:
        qa_data = json.load(f)
    qa_clean = [
        {"question": d["question"], "answer": d.get("ideal_answer", d.get("answer", ""))}
        for d in qa_data
    ]

    combined = clean_curr * curriculum_repeat + qa_clean
    out_path = f"data/combined_{len(combined)}.json"
    Path("data").mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    print(f"  커리큘럼: {len(clean_curr)}쌍 x {curriculum_repeat} = {len(clean_curr) * curriculum_repeat}쌍")
    print(f"  QA:       {len(qa_clean)}쌍")
    print(f"  합계:     {len(combined)}쌍")
    print(f"  저장:     {out_path}")
    return out_path


if __name__ == "__main__":
    pairs = generate_curriculum()

    from collections import Counter
    stages = Counter(p["stage"] for p in pairs)
    print("=== 한글 커리큘럼 통계 ===")
    for s, cnt in sorted(stages.items()):
        print(f"  Stage {s}: {cnt}쌍")
    print(f"  총 {len(pairs)}쌍")
    print()

    save_by_stage(pairs)
    print()
    print("=== 통합 데이터 생성 ===")
    merge_with_qa()
    print("\n생성 완료!")
