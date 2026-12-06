from pathlib import Path
import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent


def input_integer(prompt: str, minimum: int, maximum: int) -> int:
    while True:
        value = input(prompt).strip()
        try:
            number = int(value)
            if minimum <= number <= maximum:
                return number
            print(f"{minimum}부터 {maximum} 사이의 값을 입력해 주세요.")
        except ValueError:
            print("정수를 입력해 주세요.")


def input_choice(prompt: str, choices: tuple[str, ...]) -> str:
    while True:
        value = input(prompt).strip()
        if value in choices:
            return value
        print(f"다음 중 하나를 입력해 주세요: {', '.join(choices)}")


def main():
    model_path = BASE_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {model_path}\n먼저 train.py를 실행해 주세요."
        )

    model = joblib.load(model_path)

    print("=== 지하철 이용객 수 예측 (기능 A) ===")
    year = input_integer("연도 (예: 2026): ", 2015, 2100)
    month = input_integer("월 (1~12): ", 1, 12)
    station = input("지하철역: ").strip()
    while not station:
        station = input("지하철역을 입력해 주세요: ").strip()

    hour = input_integer("시간대 (0~23시) 예: 15 or 16: ", 0, 23)
    ride_type = input_choice("승하차구분 (승차/하차): ", ("승차", "하차"))

    data = pd.DataFrame([{
        "연도": year,
        "월": month,
        "지하철역": station,
        "시간대": hour,
        "승하차구분": ride_type,
    }])

    predicted = float(model.predict(data)[0])
    predicted = max(0.0, predicted)

    print("\n예측 결과")
    print(f"- 연도: {year}년")
    print(f"- 월: {month}월")
    print(f"- 지하철역: {station}")
    print(f"- 시간대: {hour:02d}시")
    print(f"- 승하차구분: {ride_type}")
    print(f"- 예상 이용객 수: 약 {predicted:,.0f}명")


if __name__ == "__main__":
    main()
