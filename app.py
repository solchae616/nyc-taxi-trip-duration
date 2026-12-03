from datetime import datetime, timedelta
import joblib
import numpy as np


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def manhattan_km(lat1, lon1, lat2, lon2):
    return haversine_km(lat1, lon1, lat2, lon1) + haversine_km(lat1, lon1, lat1, lon2)


def bearing_deg(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.degrees(np.arctan2(x, y))


def load_model(path="model.joblib"):
    return joblib.load(path)


def prompt_trip_inputs():
    print("\n[NYC 택시 정보 입력 - 엔터 시 기본값(맨해튼 -> JFK 공항 방향) 사용]")
    p_lat = float(input("출발 위도 (기본 40.7580): ") or "40.7580")
    p_lon = float(input("출발 경도 (기본 -73.9855): ") or "-73.9855")
    d_lat = float(input("도착 위도 (기본 40.6413): ") or "40.6413")
    d_lon = float(input("도착 경도 (기본 -73.7781): ") or "-73.7781")
    hour = int(input("출발 시각(0~23, 기본 18): ") or "18")
    dayofweek = int(input("요일(0=월 ~ 6=일, 기본 4): ") or "4")
    month = int(input("월(1~12, 기본 6): ") or "6")
    vendor_id = int(input("제조사 ID(1 또는 2, 기본 2): ") or "2")
    passenger_count = int(input("승객 수(기본 1): ") or "1")

    is_weekend = 1 if dayofweek >= 5 else 0
    is_rush_hour = 1 if hour in [7, 8, 9, 17, 18, 19] else 0
    dist_km = float(haversine_km(p_lat, p_lon, d_lat, d_lon))
    man_km = float(manhattan_km(p_lat, p_lon, d_lat, d_lon))
    brg = float(bearing_deg(p_lat, p_lon, d_lat, d_lon))
    lat_diff = abs(d_lat - p_lat)
    lon_diff = abs(d_lon - p_lon)

    features = np.array([[
        vendor_id,
        passenger_count,
        p_lon,
        p_lat,
        d_lon,
        d_lat,
        hour,
        dayofweek,
        month,
        is_weekend,
        is_rush_hour,
        dist_km,
        man_km,
        brg,
        lat_diff,
        lon_diff,
    ]])
    return features, dist_km, man_km, hour, is_rush_hour


def predict_duration_sec(model, features):
    pred = float(model.predict(features)[0])
    return max(60.0, pred)


def feature_1_duration(model):
    features, dist_km, man_km, hour, is_rush_hour = prompt_trip_inputs()
    sec = predict_duration_sec(model, features)
    mins = sec / 60.0
    print(f"\n-> 예상 이동 시간: {sec:.0f}초 (약 {mins:.1f}분)")
    print(f"-> 직선거리 {dist_km:.2f} km / 맨해튼 거리 {man_km:.2f} km | 러시 아워: {'예' if is_rush_hour else '아니오'} ({hour}시)")


def feature_2_fare_and_traffic(model):
    features, dist_km, man_km, hour, is_rush_hour = prompt_trip_inputs()
    sec = predict_duration_sec(model, features)
    miles = man_km * 0.621371
    base_fare = 3.00
    distance_fare = miles * 2.50
    time_fare = (sec / 60.0) * 0.50
    surcharge = 2.50 if (16 <= hour < 20 and features[0][7] < 5) else (1.00 if (hour >= 20 or hour < 6) else 0.0)
    est_usd = base_fare + distance_fare + time_fare + surcharge
    print(f"\n-> 예상 이동 시간: 약 {sec / 60.0:.1f}분")
    print(f"-> 개략 예상 택시 요금: 약 ${est_usd:.2f} (참고용 추정치)")
    if is_rush_hour:
        print("-> 교통 안내: 러시 아워 시간대라 정체 및 신호 대기 변수가 큽니다.")
    else:
        print("-> 교통 안내: 비교적 원활한 시간대입니다.")


def feature_3_grade_and_departure(model):
    features, _, _, _, _ = prompt_trip_inputs()
    sec = predict_duration_sec(model, features)
    buffer_min = float(input("추가 여유 시간(분, 기본 10): ") or "10")
    target_str = input("도착 목표 시각(HH:MM, 기본 19:00): ") or "19:00"

    mins = sec / 60.0
    if mins < 15:
        grade = "단거리/빠른 이동"
    elif mins <= 35:
        grade = "보통 이동"
    else:
        grade = "장거리/시간 소요 큼"

    now = datetime.now()
    target_dt = datetime.strptime(target_str, "%H:%M").replace(year=now.year, month=now.month, day=now.day)
    depart_dt = target_dt - timedelta(minutes=mins + buffer_min)

    print(f"\n-> 예상 이동 시간: 약 {mins:.1f}분 | 이동 등급: {grade}")
    print(f"-> 권장 출발 시각: {depart_dt.strftime('%H:%M')} (목표 {target_str} + 여유 {buffer_min:.0f}분 반영)")


def main():
    model = load_model("model.joblib")
    while True:
        print("\n=== NYC 택시 이동 시간 예측 CLI ===")
        print("1. 예상 이동 시간 예측")
        print("2. 예상 요금 및 시간대 혼잡 안내")
        print("3. 이동 시간 등급 및 권장 출발 시각 계산")
        print("0. 종료")
        choice = input("메뉴 선택: ").strip()

        if choice == "1":
            feature_1_duration(model)
        elif choice == "2":
            feature_2_fare_and_traffic(model)
        elif choice == "3":
            feature_3_grade_and_departure(model)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("0, 1, 2, 3 중에서 입력해 주세요.")


if __name__ == "__main__":
    main()