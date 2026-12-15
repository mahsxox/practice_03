from pathlib import Path
import json

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data/raw/citibike_202401_teaching_raw.csv"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

COORDINATE_COLUMNS = ["start_lat", "start_lng", "end_lat", "end_lng"]
STATION_ID_COLUMNS = ["start_station_id", "end_station_id"]
EXPECTED_RIDEABLE_TYPES = {"classic_bike", "electric_bike"}
EXPECTED_MEMBER_TYPES = {"member", "casual"}


def log_step(journal, step, before, after, decision):
    journal.append(
        {
            "step": step,
            "rows_before": before,
            "rows_after": after,
            "rows_removed": before - after,
            "decision": decision,
        }
    )


def convert_types(df, journal):
    before = len(df)
    out = df.copy()
    for col in ["started_at", "ended_at"]:
        was_notna = out[col].notna()
        out[col] = pd.to_datetime(out[col], errors="coerce")
        if (was_notna & out[col].isna()).any():
            raise ValueError(f"Ошибка парсинга даты в столбце {col}")
    for col in COORDINATE_COLUMNS:
        was_notna = out[col].notna()
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if (was_notna & out[col].isna()).any():
            raise ValueError(f"Ошибка парсинга числа в столбце {col}")
    for col in STATION_ID_COLUMNS:
        out[col] = out[col].astype("string")
    log_step(journal, "01_convert_types", before, len(out),
             "Даты и координаты преобразованы; ID сохранены строками; ошибки парсинга не скрыты.")
    return out


def drop_exact_duplicates(df, journal):
    before = len(df)
    out = df.drop_duplicates().copy()
    log_step(journal, "02_drop_exact_duplicates", before, len(out),
             "Удалены только полные копии строк.")
    return out


def add_duration(df, journal):
    before = len(df)
    out = df.copy()
    out["duration_sec"] = (out["ended_at"] - out["started_at"]).dt.total_seconds()
    out["duration_minutes"] = out["duration_sec"] / 60
    log_step(journal, "03_add_duration", before, len(out),
             "Длительность вычислена из меток времени.")
    return out


def drop_impossible_durations(df, journal):
    before = len(df)
    out = df[df["duration_sec"] > 0].copy()
    log_step(journal, "04_drop_impossible_durations", before, len(out),
             "Удалены только длительности <= 0.")
    return out


def handle_missing_locations(df, journal):
    before = len(df)
    out = df.copy()
    out["start_location_missing"] = out["start_station_name"].isna()
    out["end_location_missing"] = out["end_station_name"].isna()
    out["start_station_name"] = out["start_station_name"].fillna("unknown")
    out["end_station_name"] = out["end_station_name"].fillna("unknown")
    out["has_complete_coordinates"] = out[COORDINATE_COLUMNS].notna().all(axis=1)
    log_step(journal, "05_handle_missing_locations", before, len(out),
             "Поездки сохранены; пропуски помечены; координаты не импутированы.")
    return out


def add_time_and_ride_features(df, journal):
    before = len(df)
    out = df.copy()
    out["start_date"] = out["started_at"].dt.strftime("%Y-%m-%d")
    out["start_hour"] = out["started_at"].dt.hour
    out["start_weekday"] = out["started_at"].dt.weekday
    out["is_weekend"] = out["start_weekday"].isin([5, 6])
    out["is_long_ride"] = out["duration_sec"] > 24 * 3600
    out["is_same_station"] = (
        out["start_station_id"].notna()
        & out["end_station_id"].notna()
        & (out["start_station_id"] == out["end_station_id"])
    )
    log_step(journal, "06_add_time_and_ride_features", before, len(out),
             "Добавлены время, длинная поездка и возврат на ту же станцию.")
    return out


def add_straight_distance(df, journal):
    before = len(df)
    out = df.copy()
    lat1 = np.radians(out["start_lat"].to_numpy(dtype=float))
    lon1 = np.radians(out["start_lng"].to_numpy(dtype=float))
    lat2 = np.radians(out["end_lat"].to_numpy(dtype=float))
    lon2 = np.radians(out["end_lng"].to_numpy(dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    out["straight_distance_km"] = 6371.0088 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    out.loc[~out["has_complete_coordinates"], "straight_distance_km"] = np.nan
    log_step(journal, "07_add_straight_distance", before, len(out),
             "Haversine по координатам; при пропусках расстояние остаётся NaN; дорожная сеть не моделируется.")
    return out


def validate(df, journal):
    before = len(df)
    assert df["ride_id"].notna().all(), "Есть пустой ride_id"
    assert df["ride_id"].is_unique, "ride_id не уникален"
    for col in ["started_at", "ended_at", "rideable_type", "member_casual"]:
        assert df[col].notna().all(), f"Есть пропуски в {col}"
    assert (df["duration_sec"] > 0).all(), "Есть duration_sec <= 0"
    assert set(df["rideable_type"].unique()) <= EXPECTED_RIDEABLE_TYPES, "Неожиданный rideable_type"
    assert set(df["member_casual"].unique()) <= EXPECTED_MEMBER_TYPES, "Неожиданный member_casual"
    lat_ok = df["start_lat"].dropna().between(40.4, 41.0).all() and df["end_lat"].dropna().between(40.4, 41.0).all()
    lng_ok = df["start_lng"].dropna().between(-74.3, -73.6).all() and df["end_lng"].dropna().between(-74.3, -73.6).all()
    assert lat_ok, "Широты вне учебного bounding box"
    assert lng_ok, "Долготы вне учебного bounding box"
    assert (df["straight_distance_km"].dropna() >= 0).all(), "Отрицательное расстояние"
    log_step(journal, "08_validate", before, len(df),
             "Пройдены проверки ключа, полей, длительности, категорий и координат.")
    return df


def build_report(raw_df, clean_df):
    long_rides = clean_df[clean_df["is_long_ride"]]
    same_station = clean_df[clean_df["is_same_station"]]
    return {
        "rows": {
            "raw": int(len(raw_df)),
            "clean": int(len(clean_df)),
            "removed": int(len(raw_df) - len(clean_df)),
        },
        "duration_minutes": {
            "median_all": float(clean_df["duration_minutes"].median()),
            "p95_all": float(clean_df["duration_minutes"].quantile(0.95)),
            "median_long_rides_over_24h": float(long_rides["duration_minutes"].median()) if len(long_rides) else None,
        },
        "missing_end_location": {
            "rows": int(clean_df["end_location_missing"].sum()),
            "share_pct": float(clean_df["end_location_missing"].mean() * 100),
        },
        "same_station_rides": {
            "rows": int(len(same_station)),
            "median_minutes": float(same_station["duration_minutes"].median()) if len(same_station) else None,
            "median_distance_km": float(same_station["straight_distance_km"].median()) if len(same_station) else None,
        },
        "key_findings": [
            "Удалены только полные дубликаты и невозможные длительности (<= 0).",
            "Пропуски геолокации сохранены как unknown/NaN с флагами, координаты не импутированы.",
            "Dropna по координатам почти убирает длинные поездки (>24ч), поэтому его нельзя применять по умолчанию.",
        ],
    }


def main():
    raw = pd.read_csv(RAW_PATH, dtype=str)
    journal = []
    clean = (
        raw.copy()
        .pipe(convert_types, journal)
        .pipe(drop_exact_duplicates, journal)
        .pipe(add_duration, journal)
        .pipe(drop_impossible_durations, journal)
        .pipe(handle_missing_locations, journal)
        .pipe(add_time_and_ride_features, journal)
        .pipe(add_straight_distance, journal)
        .pipe(validate, journal)
    )
    journal_df = pd.DataFrame(journal)
    clean.to_csv(PROCESSED_DIR / "citibike_clean.csv", index=False)
    journal_df.to_csv(PROCESSED_DIR / "cleaning_journal.csv", index=False)
    report = build_report(raw, clean)
    (PROCESSED_DIR / "quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"raw={len(raw)} clean={len(clean)}")
    print(f"saved: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
