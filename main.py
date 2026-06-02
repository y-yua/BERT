from model import get_analyzer

# テキストファイル読み込み
FILE_PATH = "input.txt"

try:
    with open(FILE_PATH, "r", encoding="utf-8") as file:
        text = file.read()

except FileNotFoundError:
    print(f"Error: {FILE_PATH} was not found.")
    exit()


# Analyzer取得
try:
    analyzer = get_analyzer()

except Exception as e:
    print("Failed to load analyzer.")
    print(e)
    exit()


# 感情分析実行
result = analyzer.analyze_entry(text)


# 結果表示
print("\n" + "=" * 60)
print("ANALYSIS RESULT")
print("=" * 60)

print(f"\nInput Text:\n{text}")

print("\n--- Distortion Analysis ---")
print(f"Distorted Thinking: {result['is_distorted']}")
print(f"Distortion Score: {result['distortion_score']:.2f}")

print("\n--- Emotion Analysis ---")

emotion_info = result['emotion_analysis']

print(f"Primary Emotion: {emotion_info['primary_emotion']}")
print(f"Emotion Score: {emotion_info['primary_emotion_score']:.2f}")

print("\nEmotion Distribution:")

for emotion, score in emotion_info['emotions'].items():
    print(f"  {emotion}: {score:.2f}")

print("\n--- Mental Health Assessment ---")

health = result['health_assessment']

print(f"Concern Level: {health['concern_level']}")

print("Concerns:")

if health['concerns']:
    for concern in health['concerns']:
        print(f" - {concern}")
else:
    print(" - No major concerns detected.")

print("\nRecommendation:")
print(health['recommendation'])

print("=" * 60)

# ==================================================
# グラフ表示
# ==================================================

analyzer.visualize_analysis(result)