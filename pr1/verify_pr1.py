"""Автоматична самоперевірка всіх критеріїв приймання ПР1.
Запуск із папки pr1:
    python verify_pr1.py
"""
from unittest.mock import patch, MagicMock
import requests
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_all():
    print("1. Перевірка реальних міст (JSON та HTML)...")
    for city in ("Київ", "Кременчук"):
        r_json = client.get("/api/weather", params={"city": city})
        assert r_json.status_code == 200, f"Очікувався 200, отримано {r_json.status_code}"
        body = r_json.json()
        assert body["status"] == "ok"
        assert "temperature" in body["data"] and "wind_speed" in body["data"]

        r_html = client.get("/weather", params={"city": city})
        assert r_html.status_code == 200
        assert "Температура" in r_html.text
    print("   [OK] Реальні міста працюють бездоганно.")

    print("2. Перевірка порожнього рядка (має бути 400)...")
    r_empty = client.get("/api/weather", params={"city": "   "})
    assert r_empty.status_code == 400
    assert r_empty.json()["error"]["type"] == "bad_request"
    print("   [OK] Порожній ввід повертає 400.")

    print("3. Перевірка неіснуючого міста (немає поля 'results' -> 404)...")
    r_not_found = client.get("/api/weather", params={"city": "Абвгдежз123456789"})
    assert r_not_found.status_code == 404
    assert r_not_found.json()["error"]["type"] == "not_found"
    print("   [OK] Неіснуюче місто повертає 404.")

    print("4. Перевірка таймауту (має бути 504, сервер не падає)...")
    with patch("app.weather.requests.get", side_effect=requests.exceptions.Timeout):
        r_timeout = client.get("/api/weather", params={"city": "Київ"})
        assert r_timeout.status_code == 504
        assert r_timeout.json()["error"]["type"] == "timeout"
    print("   [OK] Таймаут обробляється коректно (504).")

    print("5. Перевірка недоступності зовнішнього API (має бути 503)...")
    with patch("app.weather.requests.get", side_effect=requests.exceptions.ConnectionError):
        r_unavailable = client.get("/api/weather", params={"city": "Київ"})
        assert r_unavailable.status_code == 503
        assert r_unavailable.json()["error"]["type"] == "network_unavailable"
    print("   [OK] Недоступність API обробляється коректно (503).")

    print("6. Перевірка різної реакції на 4xx та 5xx від зовнішнього API...")
    mock_500 = MagicMock(status_code=503)
    with patch("app.weather.requests.get", return_value=mock_500):
        r_5xx = client.get("/api/weather", params={"city": "Київ"})
        assert r_5xx.status_code == 503
        assert r_5xx.json()["error"]["type"] == "upstream_server_error"

    mock_400 = MagicMock(status_code=400)
    with patch("app.weather.requests.get", return_value=mock_400):
        r_4xx = client.get("/api/weather", params={"city": "Київ"})
        assert r_4xx.status_code == 400
        assert r_4xx.json()["error"]["type"] == "upstream_client_error"
    print("   [OK] Коди 4xx і 5xx розрізняються коректно.")

    print("7. Перевірка невалідного JSON (має бути 502)...")
    mock_invalid_json = MagicMock(status_code=200)
    mock_invalid_json.json.side_effect = ValueError("invalid JSON")
    with patch("app.weather.requests.get", return_value=mock_invalid_json):
        r_invalid_json = client.get("/api/weather", params={"city": "Київ"})
        assert r_invalid_json.status_code == 502
        assert r_invalid_json.json()["error"]["type"] == "bad_json"
    print("   [OK] Невалідний JSON обробляється коректно (502).")

    print("8. Перевірка несподіваної структури JSON (відсутні поля -> 502)...")
    mock_bad_json = MagicMock(status_code=200)
    mock_bad_json.json.return_value = {"results": [{"name": "Київ"}]}  # немає latitude/longitude
    with patch("app.weather.requests.get", return_value=mock_bad_json):
        r_bad = client.get("/api/weather", params={"city": "Київ"})
        assert r_bad.status_code == 502
        assert r_bad.json()["error"]["type"] == "missing_fields"
    print("   [OK] Неповний JSON перехоплюється без падіння (502).")

    print("9. Перевірка відхилення JSON неправильного типу...")
    mock_wrong_shape = MagicMock(status_code=200)
    mock_wrong_shape.json.return_value = []
    with patch("app.weather.requests.get", return_value=mock_wrong_shape):
        r_wrong_shape = client.get("/api/weather", params={"city": "Київ"})
        assert r_wrong_shape.status_code == 502
        assert r_wrong_shape.json()["error"]["type"] == "bad_format"
    print("   [OK] Неправильний тип відповіді обробляється коректно (502).")

    print("10. Перевірка параметрів запиту та timeout...")
    mock_geo = MagicMock(status_code=200)
    mock_geo.json.return_value = {
        "results": [{
            "name": "Київ",
            "country": "Україна",
            "latitude": 50.45,
            "longitude": 30.52,
        }]
    }
    mock_weather = MagicMock(status_code=200)
    mock_weather.json.return_value = {
        "current": {
            "temperature_2m": 20,
            "wind_speed_10m": 5,
            "weather_code": 0,
            "is_day": 1,
        }
    }
    with patch("app.weather.requests.get", side_effect=[mock_geo, mock_weather]) as mock_get:
        r_parameters = client.get("/api/weather", params={"city": "Київ"})
        assert r_parameters.status_code == 200
        assert mock_get.call_count == 2
        geo_call, weather_call = mock_get.call_args_list
        assert geo_call.kwargs["params"]["name"] == "Київ"
        assert geo_call.kwargs["timeout"] == 5.0
        assert weather_call.kwargs["params"]["latitude"] == 50.45
        assert weather_call.kwargs["timeout"] == 5.0
    print("   [OK] Обидва запити мають потрібні параметри та timeout.")

    print("\nУсі 10 перевірок ПР1 пройдено. Це підтверджує перевірені сценарії, але не гарантує оцінку.")


if __name__ == "__main__":
    test_all()