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


def classify_congestion(percentage: float) -> tuple[str, str]:
    if percentage < 80:
        return "여유", "현재 시간대는 이용객이 비교적 적을 것으로 예상됩니다."
    if percentage < 100:
        return "보통", "현재 시간대는 일반적인 이용 수준으로 예상됩니다."
    if percentage < 130:
        return "혼잡", "현재 시간대는 평균보다 많은 이용객이 예상되므로 여유 시간대 이용을 권장합니다."
    return "매우 혼잡", "매우 많은 이용객이 예상되므로 이동 시간을 변경하는 것을 권장합니다."


def find_alternative_hours(stats: dict, station: str, ride_type: str, current_hour: int) -> list[int]:
    lookup = stats.get("역별시간대기준", {})
    alternatives = []

    for hour in range(5, 24):
        if hour == current_hour:
            continue
        reference = lookup.get((station, hour, ride_type))
        if reference is not None:
            alternatives.append((hour, float(reference["평균"])))

    if not alternatives:
        time_averages = stats.get("시간대별평균", {})
        for hour, average in time_averages.items():
            hour = int(hour)
            if 5 <= hour <= 23 and hour != current_hour:
                alternatives.append((hour, float(average)))

    alternatives.sort(key=lambda item: item[1])
    return [hour for hour, _ in alternatives[:3]]


def main():
    model_path = BASE_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {model_path}\n먼저 train.py를 실행해 주세요."
        )

    stats_path = BASE_DIR / "stats.joblib"
    if not stats_path.exists():
        raise FileNotFoundError(
            f"통계 파일이 없습니다: {stats_path}\n먼저 train.py를 실행해 주세요."
        )

    model = joblib.load(model_path)
    stats = joblib.load(stats_path)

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

    station_time_lookup = stats.get("역별시간대기준", {})
    exact_key = (station, hour, ride_type)
    reference = station_time_lookup.get(exact_key)
    reference_source = "역·시간대·승하차구분 평균"

    if reference is None:
        station_average = stats.get("역별평균", {}).get(station)
        if station_average is not None:
            reference = {"평균": station_average}
            reference_source = "역별 전체 평균"

    if reference is None:
        time_average = stats.get("시간대별평균", {}).get(hour)
        if time_average is not None:
            reference = {"평균": time_average}
            reference_source = "시간대별 전체 평균"

    if reference is None:
        reference = {"평균": stats.get("전체평균", 0)}
        reference_source = "전체 평균"

    average_ridership = float(reference["평균"])
    if average_ridership > 0:
        percentage_of_average = (predicted / average_ridership) * 100
    else:
        percentage_of_average = 0.0

    congestion_grade, congestion_message = classify_congestion(percentage_of_average)

    print("\n예측 결과")
    print(f"- 연도: {year}년")
    print(f"- 월: {month}월")
    print(f"- 지하철역: {station}")
    print(f"- 시간대: {hour:02d}시")
    print(f"- 승하차구분: {ride_type}")
    print(f"- 예상 이용객 수: 약 {predicted:,.0f}명")
    print(f"- 평균 대비 {percentage_of_average:.1f}%")
    print(f"  기준: {reference_source} ({average_ridership:,.1f}명)")
    print(f"- 혼잡도: {congestion_grade} ({congestion_message})")

    if congestion_grade in ("혼잡", "매우 혼잡"):
        alternatives = find_alternative_hours(stats, station, ride_type, hour)
        if alternatives:
            alternative_text = ", ".join(f"{item:02d}시" for item in alternatives)
            print(f"- 대안 시간대: {alternative_text}")
        else:
            print("- 대안 시간대 데이터가 부족합니다. 가능하면 인접 시간대나 덜 붐비는 역을 이용해 주세요.")


if __name__ == "__main__":
    main()
