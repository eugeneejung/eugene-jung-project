from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd


from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


BASE_DIR = Path(__file__).resolve().parent
CSV_CANDIDATES = [
    BASE_DIR / "subway_6.csv",
    BASE_DIR / "subway6.csv",
    BASE_DIR / "subway6.csv.csv",
]


def find_csv() -> Path:
    for path in CSV_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        "CSV 파일을 찾을 수 없습니다. subway_6.csv 또는 subway6.csv.csv를 두세요."
    )


def normalize_columns(columns):
    return [re.sub(r"\s+", "", str(column).strip()) for column in columns]


def parse_period(column: str):
    match = re.search(r"(\d{2})시-(\d{2})시", column)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def load_and_melt(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="cp949")
    raw.columns = normalize_columns(raw.columns)

    required = {"사용월", "지하철역"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"필수 열이 없습니다: {sorted(missing)}")

    raw = raw.drop(columns=[column for column in raw.columns if column == "작업일자"])

    value_columns = []
    for column in raw.columns:
        if ("승차인원" in column or "하차인원" in column) and parse_period(column):
            value_columns.append(column)

    if not value_columns:
        raise ValueError("시간대별 승차/하차 열을 찾을 수 없습니다.")

    melted = raw[["사용월", "지하철역", *value_columns]].melt(
        id_vars=["사용월", "지하철역"],
        var_name="원본시간대",
        value_name="인원",
    )

    usage = pd.to_numeric(melted["사용월"], errors="coerce")
    melted["연도"] = (usage // 100).astype("Int64")
    melted["월"] = (usage % 100).astype("Int64")

    melted["지하철역"] = melted["지하철역"].astype("string").str.strip()
    melted["인원"] = pd.to_numeric(melted["인원"], errors="coerce")

    parsed = melted["원본시간대"].map(parse_period)
    melted["시간대"] = parsed.map(lambda x: x[0] if x is not None else np.nan).astype("Int64")
    melted["승하차구분"] = np.where(
        melted["원본시간대"].str.contains("승차"), "승차", "하차"
    )

    melted["인원"] = melted["인원"].clip(lower=0)

    melted = melted.dropna(subset=["연도", "월", "지하철역", "시간대", "인원"])
    melted = melted[(melted["월"] >= 1) & (melted["월"] <= 12)]

    q1 = melted.groupby(["지하철역", "시간대", "승하차구분"], observed=True)["인원"].transform("quantile", 0.25)
    q3 = melted.groupby(["지하철역", "시간대", "승하차구분"], observed=True)["인원"].transform("quantile", 0.75)
    iqr = q3 - q1
    lower = (q1 - 1.5 * iqr).clip(lower=0)
    upper = q3 + 1.5 * iqr

    # 극단값은 삭제하지 않고 그룹별 상한/하한으로 제한한다.
    melted["인원"] = melted["인원"].clip(lower=lower, upper=upper)

    return melted[["연도", "월", "지하철역", "시간대", "승하차구분", "인원"]].reset_index(drop=True)


def build_stats(data: pd.DataFrame) -> dict:
    station_time = (
        data.groupby(["지하철역", "시간대", "승하차구분"])["인원"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "평균", "median": "중앙값", "std": "표준편차", "count": "건수"})
    )

    lookup = {
        (str(row["지하철역"]), int(row["시간대"]), str(row["승하차구분"])): {
            "평균": float(row["평균"]),
            "중앙값": float(row["중앙값"]),
            "표준편차": 0.0 if pd.isna(row["표준편차"]) else float(row["표준편차"]),
            "건수": int(row["건수"]),
        }
        for _, row in station_time.iterrows()
    }

    return {
        "전체평균": float(data["인원"].mean()),
        "역별시간대기준": lookup,
        "역별평균": data.groupby("지하철역")["인원"].mean().astype(float).to_dict(),
        "시간대별평균": data.groupby("시간대")["인원"].mean().astype(float).to_dict(),
    }


def evaluate_models(data: pd.DataFrame):
    features = data[["연도", "월", "지하철역", "시간대", "승하차구분"]].copy()
    target = data["인원"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.20, random_state=42
    )

    categorical = ["지하철역", "승하차구분"]
    numeric = ["연도", "월", "시간대"]

    linear_preprocess = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", numeric),
    ])

    models = {
        "LinearRegression": Pipeline([
            ("preprocess", linear_preprocess),
            ("model", LinearRegression()),
        ]),
        "Ridge": Pipeline([
            ("preprocess", linear_preprocess),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForest": Pipeline([
            ("ordinal", ColumnTransformer([
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["지하철역", "승하차구분"]),
                ("numeric", "passthrough", numeric),
            ])),
            ("model", RandomForestRegressor(
                n_estimators=50,
                max_depth=15,
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2,
                max_samples=0.8,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("ordinal", ColumnTransformer([
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["지하철역", "승하차구분"]),
                ("numeric", "passthrough", numeric),
            ])),
            ("model", HistGradientBoostingRegressor(
                learning_rate=0.08,
                max_iter=200,
                max_depth=12,
                max_leaf_nodes=31,
                l2_regularization=2.0,
                random_state=42,
            )),
        ]),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        prediction = np.clip(prediction, 0, None)

        metrics = {
            "model": name,
            "R2": r2_score(y_test, prediction),
            "MAE": mean_absolute_error(y_test, prediction),
            "RMSE": np.sqrt(mean_squared_error(y_test, prediction)),
        }
        results.append(metrics)
        fitted[name] = model

    result_frame = pd.DataFrame(results).sort_values("R2", ascending=False)
    print("\n모델 성능 비교 (Test set)")
    print(result_frame.to_string(index=False, formatters={
        "R2": lambda x: f"{x:.4f}",
        "MAE": lambda x: f"{x:.2f}",
        "RMSE": lambda x: f"{x:.2f}",
    }))

    best_name = result_frame.iloc[0]["model"]
    if "HistGradientBoosting" in fitted:
        hist_row = result_frame.loc[result_frame["model"] == "HistGradientBoosting"]
        if not hist_row.empty and float(hist_row.iloc[0]["R2"]) >= 0.80:
            best_name = "HistGradientBoosting"

    best_model = fitted[best_name]
    selected_row = result_frame.loc[result_frame["model"] == best_name].iloc[0]
    print(f"\n최종 선택 모델: {best_name} (R2={selected_row['R2']:.4%})")

    if selected_row["R2"] < 0.80:
        print("경고: 최종 선택 모델의 R2가 0.80 미만입니다.")

    return best_name, best_model, result_frame


def main():
    csv_path = find_csv()
    data = load_and_melt(csv_path)

    print(f"원본 CSV: {csv_path.name}")
    print(f"가공 데이터 행 수: {len(data):,}")
    print(data.head(10).to_string(index=False))

    best_name, best_model, result_frame = evaluate_models(data)

    joblib.dump(best_model, BASE_DIR / "model.joblib", compress=3)

    model_size_mb = (BASE_DIR / "model.joblib").stat().st_size / (1024 * 1024)
    print(f"model.joblib 크기: {model_size_mb:.2f} MB")
    if model_size_mb > 50:
        print("경고: model.joblib이 50 MB를 초과했습니다.")

    stats = build_stats(data)
    stats["모델명"] = best_name
    stats["모델평가"] = result_frame.to_dict(orient="records")
    stats["feature_columns"] = ["연도", "월", "지하철역", "시간대", "승하차구분"]
    joblib.dump(stats, BASE_DIR / "stats.joblib", compress=3)

    print("\n저장 완료:")
    print(f"- {BASE_DIR / 'model.joblib'}")
    print(f"- {BASE_DIR / 'stats.joblib'}")


if __name__ == "__main__":
    main()
